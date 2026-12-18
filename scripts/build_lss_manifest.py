#!/usr/bin/env python3
"""Build the audited LSS MRI manifest and fixed patient-level split.

The source ZIP is read in place. No image data are extracted or copied.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image


CASE_RE = re.compile(r"^(\d{4})$")
LABEL_RE = re.compile(r"^([LR])FS([0-3])$")
GRADE_NAMES = {0: "Normal", 1: "Mild", 2: "Moderate", 3: "Severe"}


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_dicom_metadata(data: bytes) -> tuple[str | None, bool]:
    """Return StudyInstanceUID and whether a PatientID tag exists."""
    pixel_offsets = [
        offset
        for marker in (b"\xe0\x7f\x10\x00OW", b"\xe0\x7f\x10\x00OB")
        if (offset := data.find(marker)) >= 0
    ]
    meta = data[: min(pixel_offsets)] if pixel_offsets else data

    study_uid = None
    marker = b"\x20\x00\x0d\x00UI"
    offset = meta.find(marker)
    if offset >= 0 and offset + 8 <= len(meta):
        length = struct.unpack_from("<H", meta, offset + 6)[0]
        raw = meta[offset + 8 : offset + 8 + length]
        study_uid = raw.decode("ascii", errors="replace").strip("\x00 ")

    patient_id_present = b"\x10\x00\x20\x00" in meta
    return study_uid, patient_id_present


def image_info(data: bytes) -> tuple[str | None, int | None, int | None]:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image.format, image.width, image.height
    except Exception:
        return None, None, None


def allocate_counts(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Largest-remainder allocation with the required integer total."""
    quotas = [n * ratio for ratio in ratios]
    counts = [math.floor(value) for value in quotas]
    remaining = n - sum(counts)
    order = sorted(range(3), key=lambda i: quotas[i] - counts[i], reverse=True)
    for idx in order[:remaining]:
        counts[idx] += 1
    return counts[0], counts[1], counts[2]


def build_manifest(zip_path: Path, out_dir: Path, seed: int) -> dict:
    names = set()
    with ZipFile(zip_path) as archive:
        names = set(archive.namelist())

        dicom_files: dict[str, list[str]] = defaultdict(list)
        detection_images: dict[str, dict[str, str]] = defaultdict(dict)
        detection_xml: dict[str, list[str]] = defaultdict(list)
        detection_txt: dict[str, list[str]] = defaultdict(list)
        middle_images: dict[str, dict[str, str]] = defaultdict(dict)
        mask_images: dict[str, dict[str, str]] = defaultdict(dict)
        mask_xml: dict[str, dict[str, str]] = defaultdict(dict)

        for name in sorted(names):
            parts = name.split("/")
            if (
                len(parts) == 3
                and parts[0] == "Segmentation"
                and CASE_RE.fullmatch(parts[2][:4])
            ):
                subdir, filename = parts[1], parts[2]
                case_id = filename[:4]
                if subdir == "Middle_Slice" and filename.endswith(".png"):
                    middle_images[case_id][Path(filename).stem] = name
                elif subdir == "Masks" and filename.endswith(".png"):
                    stem = Path(filename).stem
                    if stem.endswith("M"):
                        mask_images[case_id][stem[:-1]] = name
                elif subdir == "Masks" and filename.endswith(".xml"):
                    mask_xml[case_id][Path(filename).stem] = name
                continue
            if len(parts) != 3 or not CASE_RE.fullmatch(parts[1]):
                continue
            top, case_id, filename = parts
            if top == "DICOM" and filename.endswith(".dcm"):
                dicom_files[case_id].append(name)
            elif top == "Foramina_Detection":
                stem = Path(filename).stem
                if filename.endswith(".png"):
                    detection_images[case_id][stem] = name
                elif filename.endswith(".xml"):
                    detection_xml[case_id].append(name)
                elif filename.endswith(".txt") and filename != "classes.txt":
                    detection_txt[case_id].append(name)

        all_cases = sorted(
            set(dicom_files)
            | set(detection_images)
            | set(detection_xml)
            | set(middle_images)
            | set(mask_images)
            | set(mask_xml)
        )
        expected_cases = [f"{idx:04d}" for idx in range(1, 501)]
        if all_cases != expected_cases:
            raise ValueError("Case directories do not match the expected 0001-0500 cohort.")

        case_rows = []
        label_rows = []
        segmentation_rows = []
        global_study_uids: dict[str, set[str]] = defaultdict(set)
        patient_id_present = 0
        dicom_files_examined = 0

        for case_id in all_cases:
            study_uids = set()
            for dicom_name in dicom_files[case_id]:
                with archive.open(dicom_name) as handle:
                    data = handle.read(65536)
                study_uid, has_patient_id = parse_dicom_metadata(data)
                dicom_files_examined += 1
                patient_id_present += int(has_patient_id)
                if study_uid:
                    study_uids.add(study_uid)
                    global_study_uids[study_uid].add(case_id)

            boxes_for_case = []
            usable_boxes_for_case = []
            usable_images_for_case = set()
            image_dimensions_mismatch = 0
            bbox_invalid = 0

            for xml_name in sorted(detection_xml[case_id]):
                image_stem = Path(xml_name).stem
                image_name = detection_images[case_id].get(image_stem)
                image_format = None
                image_width = None
                image_height = None
                if image_name:
                    with archive.open(image_name) as handle:
                        image_data = handle.read()
                    image_format, image_width, image_height = image_info(image_data)

                with archive.open(xml_name) as handle:
                    import xml.etree.ElementTree as ET

                    root = ET.parse(handle).getroot()

                xml_width = int(root.findtext("size/width") or 0)
                xml_height = int(root.findtext("size/height") or 0)
                if image_name and (xml_width, xml_height) != (
                    image_width,
                    image_height,
                ):
                    image_dimensions_mismatch += 1

                for object_idx, obj in enumerate(root.findall("object"), start=1):
                    name = (obj.findtext("name") or "").strip()
                    level = (obj.findtext("level") or "").strip()
                    match = LABEL_RE.fullmatch(name)
                    bbox = obj.find("bndbox")
                    if not match or bbox is None:
                        raise ValueError(
                            f"Unsupported annotation in {xml_name}: name={name!r}, level={level!r}"
                        )
                    side, grade = match.group(1), int(match.group(2))
                    xmin = int(float(bbox.findtext("xmin") or -1))
                    ymin = int(float(bbox.findtext("ymin") or -1))
                    xmax = int(float(bbox.findtext("xmax") or -1))
                    ymax = int(float(bbox.findtext("ymax") or -1))

                    bbox_ok = bool(
                        image_name
                        and image_width
                        and image_height
                        and 0 <= xmin < xmax <= image_width
                        and 0 <= ymin < ymax <= image_height
                    )
                    if image_name and not bbox_ok:
                        bbox_invalid += 1

                    row = {
                        "box_id": f"{case_id}_{image_stem}_{object_idx}",
                        "case_id": case_id,
                        "patient_group": case_id,
                        "level": level,
                        "side": side,
                        "grade": grade,
                        "grade_name": GRADE_NAMES[grade],
                        "xml_path": xml_name,
                        "image_path": image_name or "",
                        "image_present": bool(image_name),
                        "image_format": image_format or "missing",
                        "image_width": image_width,
                        "image_height": image_height,
                        "xmin": xmin,
                        "ymin": ymin,
                        "xmax": xmax,
                        "ymax": ymax,
                        "usable": bool(image_name and bbox_ok),
                    }
                    label_rows.append(row)
                    boxes_for_case.append(row)
                    if row["usable"]:
                        usable_boxes_for_case.append(row)
                        usable_images_for_case.add(image_name)

            # The single TXT label file is retained only in the audit summary.
            txt_rows = []
            for txt_name in sorted(detection_txt[case_id]):
                with archive.open(txt_name) as handle:
                    lines = [
                        line.strip()
                        for line in handle.read().decode("utf-8", errors="replace").splitlines()
                        if line.strip()
                    ]
                txt_rows.append(
                    {
                        "path": txt_name,
                        "row_count": len(lines),
                        "class_ids": sorted(
                            {line.split()[0] for line in lines if line.split()}
                        ),
                    }
                )

            grade_counts = Counter(row["grade"] for row in usable_boxes_for_case)
            max_grade = (
                max(row["grade"] for row in usable_boxes_for_case)
                if usable_boxes_for_case
                else None
            )
            if not detection_xml[case_id]:
                exclusion_reason = "no_semantic_labels"
            elif not usable_boxes_for_case:
                exclusion_reason = "no_paired_usable_label_image"
            else:
                exclusion_reason = ""

            dicom_stems = {Path(name).stem for name in dicom_files[case_id]}
            image_stems = set(detection_images[case_id])

            case_rows.append(
                {
                    "case_id": case_id,
                    "patient_group": case_id,
                    "dicom_count": len(dicom_files[case_id]),
                    "study_uid_count": len(study_uids),
                    "detection_image_count": len(detection_images[case_id]),
                    "dicom_only_count": len(dicom_stems - image_stems),
                    "detection_only_count": len(image_stems - dicom_stems),
                    "label_xml_slice_count": len(detection_xml[case_id]),
                    "semantic_box_count": len(boxes_for_case),
                    "usable_label_slice_count": len(usable_images_for_case),
                    "usable_semantic_box_count": len(usable_boxes_for_case),
                    "grade_0_boxes": grade_counts[0],
                    "grade_1_boxes": grade_counts[1],
                    "grade_2_boxes": grade_counts[2],
                    "grade_3_boxes": grade_counts[3],
                    "case_max_usable_grade": max_grade,
                    "case_max_usable_label": (
                        GRADE_NAMES[max_grade] if max_grade is not None else ""
                    ),
                    "exclusion_reason": exclusion_reason,
                    "image_dimension_mismatches": image_dimensions_mismatch,
                    "invalid_bboxes": bbox_invalid,
                    "txt_anomalies": len(txt_rows),
                }
            )

            middle_map = middle_images[case_id]
            masks_map = mask_images[case_id]
            xml_map = mask_xml[case_id]
            seg_stems = set(middle_map)
            mask_ok = (
                seg_stems == set(masks_map) == set(xml_map) and len(seg_stems) == 1
            )
            seg_stem = next(iter(seg_stems)) if len(seg_stems) == 1 else ""
            seg_object_count = 0
            seg_classes = []
            if seg_stem and seg_stem in xml_map:
                with archive.open(xml_map[seg_stem]) as handle:
                    import xml.etree.ElementTree as ET

                    seg_root = ET.parse(handle).getroot()
                seg_objects = seg_root.findall("object")
                seg_object_count = len(seg_objects)
                seg_classes = sorted(
                    {
                        (obj.findtext("name") or "").strip()
                        for obj in seg_objects
                        if (obj.findtext("name") or "").strip()
                    }
                )
            segmentation_rows.append(
                {
                    "case_id": case_id,
                    "middle_slice_path": middle_map.get(seg_stem, ""),
                    "mask_path": masks_map.get(seg_stem, ""),
                    "xml_path": xml_map.get(seg_stem, ""),
                    "exact_one_to_one": mask_ok,
                    "object_count": seg_object_count,
                    "class_count": len(seg_classes),
                    "classes": ";".join(seg_classes),
                }
            )

        # Fixed patient-level split of eligible cases, stratified by case maximum grade.
        case_df = pd.DataFrame(case_rows)
        eligible = case_df.loc[
            case_df["usable_semantic_box_count"] > 0
        ].copy()
        ratios = (0.60, 0.20, 0.20)
        rng = np.random.default_rng(seed)
        split_by_case: dict[str, str] = {}

        for grade in sorted(GRADE_NAMES):
            ids = sorted(
                eligible.loc[
                    eligible["case_max_usable_grade"] == grade, "case_id"
                ].tolist()
            )
            counts = allocate_counts(len(ids), ratios)
            shuffled = list(ids)
            rng.shuffle(shuffled)
            start = 0
            for split_name, count in zip(("train", "val", "test"), counts, strict=True):
                for case_id in shuffled[start : start + count]:
                    split_by_case[case_id] = split_name
                start += count

        split_rows = []
        for _, row in case_df.iterrows():
            case_id = row["case_id"]
            if case_id in split_by_case:
                exclusion_reason = ""
                split = split_by_case[case_id]
            else:
                exclusion_reason = row["exclusion_reason"]
                split = ""
            split_rows.append(
                {
                    "case_id": case_id,
                    "patient_group": case_id,
                    "split": split,
                    "exclusion_reason": exclusion_reason,
                    "case_max_usable_grade": row["case_max_usable_grade"],
                    "case_max_usable_label": row["case_max_usable_label"],
                }
            )
        split_df = pd.DataFrame(split_rows)
        split_map = dict(zip(split_df["case_id"], split_df["split"], strict=True))

        # Attach split labels to usable boxes only.
        for row in label_rows:
            row["split"] = split_map.get(row["case_id"], "") if row["usable"] else ""

        case_df["split"] = case_df["case_id"].map(split_map).fillna("")
        case_df["exclusion_reason"] = np.where(
            case_df["usable_semantic_box_count"] > 0,
            "",
            case_df["exclusion_reason"],
        )

        label_df = pd.DataFrame(label_rows).sort_values(["case_id", "image_path", "box_id"])
        seg_df = pd.DataFrame(segmentation_rows).sort_values("case_id")

        case_df = case_df.sort_values("case_id")
        split_df = split_df.sort_values("case_id")

        if label_df.loc[label_df["usable"], "case_id"].nunique() != eligible.shape[0]:
            raise ValueError("Eligible-case count does not match usable label rows.")
        split_case_sets = {
            split_name: set(split_df.loc[split_df["split"] == split_name, "case_id"])
            for split_name in ("train", "val", "test")
        }
        if (
            split_case_sets["train"] & split_case_sets["val"]
            or split_case_sets["train"] & split_case_sets["test"]
            or split_case_sets["val"] & split_case_sets["test"]
        ):
            raise ValueError("Patient leakage detected in split.")

        usable_label_df = label_df.loc[label_df["usable"]].copy()
        unit_grades: dict[tuple[str, str, str], set[int]] = defaultdict(set)
        for _, row in usable_label_df.iterrows():
            unit_grades[(row["case_id"], row["side"], row["level"])].add(
                int(row["grade"])
            )
        box_grade_distribution = {
            GRADE_NAMES[grade]: int(count)
            for grade, count in usable_label_df["grade"]
            .value_counts()
            .sort_index()
            .items()
        }
        case_max_distribution = {
            GRADE_NAMES[grade]: int(count)
            for grade, count in eligible["case_max_usable_grade"]
            .value_counts()
            .sort_index()
            .items()
        }
        unique_image_formats = (
            usable_label_df.drop_duplicates("image_path")["image_format"]
            .value_counts()
            .to_dict()
        )
        split_box_counts = {
            split_name: {
                GRADE_NAMES[grade]: int(count)
                for grade, count in usable_label_df.loc[
                    usable_label_df["split"] == split_name, "grade"
                ]
                .value_counts()
                .sort_index()
                .items()
            }
            for split_name in ("train", "val", "test")
        }
        split_case_counts = {
            split_name: int(split_df["split"].eq(split_name).sum())
            for split_name in ("train", "val", "test")
        }

        summary = {
            "source_zip": str(zip_path),
            "source_zip_bytes": zip_path.stat().st_size,
            "source_zip_sha256": sha256_file(zip_path),
            "label_ontology": GRADE_NAMES,
            "counts": {
                "cases": len(all_cases),
                "dicom_files": dicom_files_examined,
                "detection_images": int(case_df["detection_image_count"].sum()),
                "label_xml_slices": int(case_df["label_xml_slice_count"].sum()),
                "semantic_boxes": int(len(label_df)),
                "usable_label_slices": int(
                    len(
                        usable_label_df[["case_id", "image_path"]].drop_duplicates()
                    )
                ),
                "usable_semantic_boxes": int(len(usable_label_df)),
                "eligible_cases": int(len(eligible)),
                "segmentation_triplets": int(seg_df["exact_one_to_one"].sum()),
                "segmentation_objects": int(seg_df["object_count"].sum()),
                "segmentation_class_count": len(
                    {
                        class_name
                        for value in seg_df["classes"]
                        for class_name in value.split(";")
                        if class_name
                    }
                ),
                "unique_study_uids": len(global_study_uids),
                "dicom_files_with_patient_id_before_pixel": patient_id_present,
            },
            "class_distribution": {
                "usable_box_counts": box_grade_distribution,
                "eligible_case_max_counts": case_max_distribution,
                "patient_side_level_units": len(unit_grades),
                "units_with_grade_variation_across_slices": sum(
                    len(grades) > 1 for grades in unit_grades.values()
                ),
                "usable_label_image_formats": unique_image_formats,
            },
            "exclusions": case_df.loc[
                case_df["exclusion_reason"] != "",
                ["case_id", "exclusion_reason"],
            ].to_dict(orient="records"),
            "anomalies": {
                "dicom_only_images": int(case_df["dicom_only_count"].sum()),
                "detection_only_images": int(case_df["detection_only_count"].sum()),
                "cases_with_dicom_detection_mismatch": int(
                    (
                        (case_df["dicom_only_count"] > 0)
                        | (case_df["detection_only_count"] > 0)
                    ).sum()
                ),
                "label_images_missing": int(
                    label_df.loc[
                        ~label_df["image_present"], "xml_path"
                    ].nunique()
                ),
                "jpeg_content_with_png_extension": int(
                    label_df.loc[
                        label_df["image_present"]
                        & label_df["image_format"].eq("JPEG"),
                        "image_path",
                    ].nunique()
                ),
                "invalid_boxes": int((~label_df["usable"] & label_df["image_present"]).sum()),
                "txt_anomalies": int(case_df["txt_anomalies"].sum()),
            },
            "split": {
                "seed": seed,
                "ratios": {"train": 0.60, "val": 0.20, "test": 0.20},
                "stratification": "case_max_usable_grade",
                "case_counts": split_case_counts,
                "box_grade_counts": split_box_counts,
            },
        }

        out_dir.mkdir(parents=True, exist_ok=True)
        case_df.to_csv(out_dir / "case_manifest.csv", index=False)
        label_df.to_csv(out_dir / "label_manifest.csv", index=False)
        seg_df.to_csv(out_dir / "segmentation_manifest.csv", index=False)
        split_df.to_csv(out_dir / "patient_split.csv", index=False)
        with (out_dir / "manifest_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

        report_lines = [
            "# LSS MRI manifest 与患者级划分 v1",
            "",
            "## 核心计数",
            "",
            f"- 病例目录：{summary['counts']['cases']}",
            f"- DICOM：{summary['counts']['dicom_files']}",
            f"- Foramina_Detection 图片：{summary['counts']['detection_images']}",
            f"- 语义 XML 切片 / 边界框：{summary['counts']['label_xml_slices']} / "
            f"{summary['counts']['semantic_boxes']}",
            f"- 可用标注切片 / 边界框：{summary['counts']['usable_label_slices']} / "
            f"{summary['counts']['usable_semantic_boxes']}",
            f"- 纳入患者级划分：{summary['counts']['eligible_cases']} 例",
            f"- Segmentation 一一对应病例：{summary['counts']['segmentation_triplets']}；"
            f"多边形对象：{summary['counts']['segmentation_objects']}",
            "",
            "## 类别分布",
            "",
            "| 等级 | ROI 框数 | 病例最高等级数 |",
            "|---|---:|---:|",
        ]
        for grade_name in GRADE_NAMES.values():
            report_lines.append(
                f"| {grade_name} | {box_grade_distribution.get(grade_name, 0)} | "
                f"{case_max_distribution.get(grade_name, 0)} |"
            )
        report_lines.extend(
            [
                "",
                f"- 患者 × 侧别 × 节段单元：{len(unit_grades)}；"
                f"其中跨切片出现不同等级："
                f"{summary['class_distribution']['units_with_grade_variation_across_slices']}。",
                "- 因此该基线保留 ROI 级标签，不将跨切片冲突等级直接折叠为患者级单标签。",
                "",
                "## 固定划分",
                "",
                f"- 种子：{seed}；比例 60%/20%/20%；按病例最高可用等级分层。",
                f"- 病例数：训练 {split_case_counts['train']}、验证 {split_case_counts['val']}、"
                f"测试 {split_case_counts['test']}。",
                "",
                "## 排除与异常",
                "",
                "- 31 个病例无语义标注；病例 0329 的标注 XML 没有对应图片。"
                "两者均不进入调整后的训练/验证/测试划分。",
                "- 未标注切片不视为 Normal 或负样本。",
                "- 2 张标注图片扩展名为 `.png` 但内容为 JPEG；读取时按内容识别。",
                "- 病例 0267 的 TXT 类别号无法映射到左右侧、节段和等级，未纳入标签。",
                "",
            ]
        )
        (out_dir / "manifest_report.md").write_text(
            "\n".join(report_lines), encoding="utf-8"
        )

        return summary


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip",
        type=Path,
        default=root
        / "data/raw/LSS_MRI_AISSLab_V4/LSS MRI AISSLab Dataset_V0.2.zip",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "artifacts/lss_manifest_v1",
    )
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()

    summary = build_manifest(args.zip.resolve(), args.out_dir.resolve(), args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
