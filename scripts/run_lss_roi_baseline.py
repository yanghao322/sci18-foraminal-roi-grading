#!/usr/bin/env python3
"""Patient-grouped ROI four-class baseline for LSS MRI AISSLab.

The baseline uses only the provided bounding boxes. It does not train a detector
and does not treat unlabeled slices as negative examples.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


GRADE_NAMES = {0: "Normal", 1: "Mild", 2: "Moderate", 3: "Severe"}
LABELS = [0, 1, 2, 3]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = (predicted == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    for idx in range(n_bins):
        if idx == n_bins - 1:
            mask = (confidence >= bins[idx]) & (confidence <= bins[idx + 1])
        else:
            mask = (confidence >= bins[idx]) & (confidence < bins[idx + 1])
        count = int(mask.sum())
        if count:
            mean_conf = float(confidence[mask].mean())
            mean_acc = float(correct[mask].mean())
            ece += (count / len(y_true)) * abs(mean_conf - mean_acc)
        else:
            mean_conf = None
            mean_acc = None
        rows.append(
            {
                "bin_lower": float(bins[idx]),
                "bin_upper": float(bins[idx + 1]),
                "count": count,
                "mean_confidence": mean_conf,
                "accuracy": mean_acc,
            }
        )
    return float(ece), rows


def evaluate(y_true: np.ndarray, probs: np.ndarray) -> dict:
    predicted = probs.argmax(axis=1)
    one_hot = np.eye(len(LABELS))[y_true]
    per_class = classification_report(
        y_true,
        predicted,
        labels=LABELS,
        target_names=[GRADE_NAMES[label] for label in LABELS],
        output_dict=True,
        zero_division=0,
    )
    try:
        auroc = float(
            roc_auc_score(
                y_true,
                probs,
                multi_class="ovr",
                average="macro",
                labels=LABELS,
            )
        )
    except ValueError:
        auroc = None
    ece, reliability = calibration_error(y_true, probs)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "macro_f1": float(f1_score(y_true, predicted, labels=LABELS, average="macro")),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, predicted, weights="quadratic", labels=LABELS)
        ),
        "macro_auroc_ovr": auroc,
        "nll_log_loss": float(log_loss(y_true, probs, labels=LABELS)),
        "multiclass_brier_sum": float(
            np.mean(np.sum((probs - one_hot) ** 2, axis=1))
        ),
        "brier_macro_per_class": float(
            np.mean(np.mean((probs - one_hot) ** 2, axis=0))
        ),
        "ece_10bin": ece,
        "per_class": {
            name: {
                "precision": float(values["precision"]),
                "recall": float(values["recall"]),
                "f1": float(values["f1-score"]),
                "support": int(values["support"]),
            }
            for name, values in per_class.items()
            if name in GRADE_NAMES.values()
        },
        "confusion_matrix": confusion_matrix(
            y_true, predicted, labels=LABELS
        ).tolist(),
        "reliability_bins": reliability,
    }


def crop_roi(
    image: Image.Image,
    xmin: int,
    ymin: int,
    xmax: int,
    ymax: int,
    output_size: int,
    context_scale: float,
) -> np.ndarray:
    box_width = xmax - xmin
    box_height = ymax - ymin
    side = max(8, int(round(max(box_width, box_height) * context_scale)))
    center_x = (xmin + xmax) / 2.0
    center_y = (ymin + ymax) / 2.0
    left = int(round(center_x - side / 2.0))
    top = int(round(center_y - side / 2.0))

    canvas = Image.new("L", (side, side), 0)
    image_left = max(0, left)
    image_top = max(0, top)
    image_right = min(image.width, left + side)
    image_bottom = min(image.height, top + side)
    if image_right > image_left and image_bottom > image_top:
        crop = image.crop((image_left, image_top, image_right, image_bottom))
        canvas.paste(crop, (image_left - left, image_top - top))

    resized = canvas.resize((output_size, output_size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    low, high = np.percentile(array, [1.0, 99.0])
    if high > low:
        array = np.clip((array - low) / (high - low), 0.0, 1.0)
    else:
        array = np.zeros_like(array)
    return array


def hog_like_features(array: np.ndarray) -> np.ndarray:
    height, width = array.shape
    gy, gx = np.gradient(array)
    magnitude = np.hypot(gx, gy)
    orientation = (np.arctan2(gy, gx) % np.pi) / np.pi
    orientation_bin = np.minimum((orientation * 8).astype(int), 7)

    cells_per_axis = 4
    cell_height = height // cells_per_axis
    cell_width = width // cells_per_axis
    histogram = np.zeros((cells_per_axis, cells_per_axis, 8), dtype=np.float32)
    for cell_y in range(cells_per_axis):
        for cell_x in range(cells_per_axis):
            y0, y1 = cell_y * cell_height, (cell_y + 1) * cell_height
            x0, x1 = cell_x * cell_width, (cell_x + 1) * cell_width
            np.add.at(
                histogram[cell_y, cell_x],
                orientation_bin[y0:y1, x0:x1].ravel(),
                magnitude[y0:y1, x0:x1].ravel(),
            )
    for cell_y in range(cells_per_axis):
        for cell_x in range(cells_per_axis):
            vector = histogram[cell_y, cell_x]
            norm = np.sqrt(np.sum(vector**2) + 1e-6)
            vector = np.clip(vector / norm, 0.2, None)
            norm = np.sqrt(np.sum(vector**2) + 1e-6)
            histogram[cell_y, cell_x] = vector / norm / 2.0

    return np.concatenate(
        [array.ravel(), histogram.ravel()]
    ).astype(np.float32)


def extract_features(
    zip_path: Path,
    label_df: pd.DataFrame,
    output_size: int,
    context_scale: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    from zipfile import ZipFile

    rows = label_df.reset_index(drop=True).copy()
    rows["manifest_index"] = np.arange(len(rows), dtype=int)
    feature_rows = [None] * len(rows)

    with ZipFile(zip_path) as archive:
        for image_path, group in rows.groupby("image_path", sort=False):
            with archive.open(image_path) as handle:
                image_bytes = handle.read()
            with Image.open(io.BytesIO(image_bytes)) as source:
                gray = source.convert("L")
                for manifest_index, row in group.iterrows():
                    roi = crop_roi(
                        gray,
                        int(row["xmin"]),
                        int(row["ymin"]),
                        int(row["xmax"]),
                        int(row["ymax"]),
                        output_size=output_size,
                        context_scale=context_scale,
                    )
                    feature_rows[int(row["manifest_index"])] = hog_like_features(roi)

    if any(value is None for value in feature_rows):
        raise RuntimeError("Failed to extract one or more ROI features.")
    return np.stack(feature_rows), rows


def make_classifier(c_value: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    solver="lbfgs",
                    max_iter=3000,
                    random_state=seed,
                ),
            ),
        ]
    )


def decision_logits(model: Pipeline, features: np.ndarray) -> np.ndarray:
    scaled = model.named_steps["scale"].transform(features)
    logits = model.named_steps["clf"].decision_function(scaled)
    if logits.ndim == 1:
        logits = np.column_stack([-logits, logits])
    return np.asarray(logits, dtype=np.float64)


def temperature_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits / temperature)


def select_regularization(
    features: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    c_values: list[float],
    folds: int,
    seed: int,
) -> tuple[float, list[dict]]:
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    )
    splits = list(splitter.split(features, target, groups))
    records = []

    for c_value in c_values:
        losses = []
        macro_f1s = []
        balanced_accuracies = []
        for train_idx, valid_idx in splits:
            model = make_classifier(c_value, seed)
            model.fit(features[train_idx], target[train_idx])
            probabilities = model.predict_proba(features[valid_idx])
            predicted = probabilities.argmax(axis=1)
            losses.append(
                float(log_loss(target[valid_idx], probabilities, labels=LABELS))
            )
            macro_f1s.append(
                float(
                    f1_score(
                        target[valid_idx],
                        predicted,
                        labels=LABELS,
                        average="macro",
                    )
                )
            )
            balanced_accuracies.append(
                float(balanced_accuracy_score(target[valid_idx], predicted))
            )
        records.append(
            {
                "C": c_value,
                "mean_log_loss": float(np.mean(losses)),
                "sd_log_loss": float(np.std(losses, ddof=1)),
                "mean_macro_f1": float(np.mean(macro_f1s)),
                "mean_balanced_accuracy": float(np.mean(balanced_accuracies)),
            }
        )

    best = min(records, key=lambda row: (row["mean_log_loss"], -row["mean_macro_f1"]))
    return float(best["C"]), records


def select_temperature(logits: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        probabilities = temperature_probs(logits, temperature)
        return float(log_loss(target, probabilities, labels=LABELS))

    result = minimize_scalar(
        objective,
        bounds=(np.log(0.1), np.log(10.0)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    temperature = float(np.exp(result.x))
    return temperature, float(result.fun)


def write_report(
    out_dir: Path,
    summary: dict,
    metrics: dict,
    split_info: dict,
) -> None:
    lines = [
        "# LSS MRI ROI 四分类基线报告 v1",
        "",
        "## 数据与划分",
        "",
        "- 输入：提供的 Foramina_Detection 边界框与对应图像；不使用未标注切片作为负样本。",
        f"- 可用病例：{split_info['eligible_cases']}；可用 ROI：{split_info['usable_boxes']}。",
        f"- 固定患者级划分：训练 {split_info['case_counts']['train']} 例、"
        f"验证 {split_info['case_counts']['val']} 例、测试 {split_info['case_counts']['test']} 例。",
        f"- 划分种子：{split_info['seed']}；分层变量：病例最高可用等级。",
        "",
        "## 基线方法",
        "",
        "- ROI 以边界框为中心扩展为正方形，扩展系数 "
        f"{metrics['config']['context_scale']}，缩放到 "
        f"{metrics['config']['roi_size']}×{metrics['config']['roi_size']} 灰度图。",
        "- 特征：对比度归一化像素与 4×4 单元方向梯度直方图；仅使用图像内容。",
        "- 分类器：标准化后的多分类 L2 Logistic Regression。",
        f"- 训练集患者分组 {metrics['config']['cv_folds']} 折交叉验证选择 C="
        f"{metrics['selected_C']}；验证集拟合温度 T={metrics['temperature']:.4f}；测试集未参与调参。",
        "",
        "## 测试集结果",
        "",
        "| 模型 | Accuracy | Balanced acc. | Macro-F1 | QWK | Macro AUROC | NLL | Brier(sum) | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    majority = metrics["majority_baseline_test"]
    calibrated = metrics["test_calibrated"]
    lines.append(
        f"| 多数类 | {majority['accuracy']:.3f} | {majority['balanced_accuracy']:.3f} | "
        f"{majority['macro_f1']:.3f} | {majority['quadratic_weighted_kappa']:.3f} | "
        f"{majority['macro_auroc_ovr']:.3f} | {majority['nll_log_loss']:.3f} | "
        f"{majority['multiclass_brier_sum']:.3f} | {majority['ece_10bin']:.3f} |"
    )
    lines.append(
        f"| ROI+LogReg（校准） | {calibrated['accuracy']:.3f} | "
        f"{calibrated['balanced_accuracy']:.3f} | {calibrated['macro_f1']:.3f} | "
        f"{calibrated['quadratic_weighted_kappa']:.3f} | {calibrated['macro_auroc_ovr']:.3f} | "
        f"{calibrated['nll_log_loss']:.3f} | {calibrated['multiclass_brier_sum']:.3f} | "
        f"{calibrated['ece_10bin']:.3f} |"
    )
    lines.extend(
        [
            "",
            "### 各类别表现（校准后测试集）",
            "",
            "| 类别 | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for grade_name in GRADE_NAMES.values():
        values = calibrated["per_class"][grade_name]
        lines.append(
            f"| {grade_name} | {values['precision']:.3f} | {values['recall']:.3f} | "
            f"{values['f1']:.3f} | {values['support']} |"
        )
    lines.extend(
        [
            "",
            "### 校准前后（测试集）",
            "",
            "| 状态 | Macro-F1 | NLL | Brier(sum) | ECE |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in (("test_uncalibrated", "未校准"), ("test_calibrated", "温度校准")):
        values = metrics[key]
        lines.append(
            f"| {label} | {values['macro_f1']:.3f} | {values['nll_log_loss']:.3f} | "
            f"{values['multiclass_brier_sum']:.3f} | {values['ece_10bin']:.3f} |"
        )
    validation_before = metrics["validation_uncalibrated"]["ece_10bin"]
    validation_after = metrics["validation_calibrated"]["ece_10bin"]
    test_before = metrics["test_uncalibrated"]["ece_10bin"]
    test_after = metrics["test_calibrated"]["ece_10bin"]
    lines.extend(
        [
            "",
            f"- 温度校准使验证集 ECE 从 {validation_before:.3f} 变为 "
            f"{validation_after:.3f}；测试集 ECE 从 {test_before:.3f} 变为 "
            f"{test_after:.3f}。验证集上的校准收益未在测试集复现，因此不宣称校准改善。",
        ]
    )
    lines.extend(
        [
            "",
            "## 边界",
            "",
            "- 这是基于人工提供边界框的图像分级基线，不是端到端检测器。",
            "- 结果只表示影像学椎间孔狭窄分级表现，不能解释为神经根刺激、穿刺安全或临床获益概率。",
            "- 测试集仅用于最终评估；验证集用于温度校准，因此该基线尚非外部验证。",
            "",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_baseline(
    zip_path: Path,
    manifest_dir: Path,
    out_dir: Path,
    seed: int,
    roi_size: int,
    context_scale: float,
    c_values: list[float],
    folds: int,
) -> dict:
    label_df = pd.read_csv(manifest_dir / "label_manifest.csv", dtype={"case_id": str})
    split_df = pd.read_csv(manifest_dir / "patient_split.csv", dtype={"case_id": str})
    summary = json.loads((manifest_dir / "manifest_summary.json").read_text(encoding="utf-8"))

    label_df = label_df.loc[label_df["usable"].astype(bool)].copy()
    label_df = label_df.merge(
        split_df[["case_id", "split"]],
        on="case_id",
        how="left",
        suffixes=("", "_patient_split"),
        validate="many_to_one",
    )
    if not (
        label_df["split"].fillna("") == label_df["split_patient_split"].fillna("")
    ).all():
        raise ValueError("Label manifest and patient split disagree.")
    label_df["split"] = label_df["split_patient_split"].fillna("")
    label_df = label_df.drop(columns="split_patient_split")
    if (label_df["split"] == "").any():
        raise ValueError("Usable ROI without a patient-level split assignment.")

    features, rows = extract_features(
        zip_path,
        label_df,
        output_size=roi_size,
        context_scale=context_scale,
    )
    target = rows["grade"].to_numpy(dtype=int)
    split = rows["split"].to_numpy()
    groups = rows["case_id"].to_numpy()

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"
    if not (
        set(groups[train_mask]).isdisjoint(groups[val_mask])
        and set(groups[train_mask]).isdisjoint(groups[test_mask])
        and set(groups[val_mask]).isdisjoint(groups[test_mask])
    ):
        raise ValueError("Patient leakage detected before baseline training.")

    best_c, cv_records = select_regularization(
        features[train_mask],
        target[train_mask],
        groups[train_mask],
        c_values,
        folds,
        seed,
    )
    model = make_classifier(best_c, seed)
    model.fit(features[train_mask], target[train_mask])

    val_logits = decision_logits(model, features[val_mask])
    test_logits = decision_logits(model, features[test_mask])
    temperature, _ = select_temperature(val_logits, target[val_mask])

    val_uncalibrated = softmax(val_logits)
    val_calibrated = temperature_probs(val_logits, temperature)
    test_uncalibrated = softmax(test_logits)
    test_calibrated = temperature_probs(test_logits, temperature)

    train_count = np.bincount(target[train_mask], minlength=len(LABELS))
    class_prior = train_count / train_count.sum()
    majority_class = int(class_prior.argmax())
    majority_probabilities = np.tile(class_prior, (int(test_mask.sum()), 1))

    metrics = {
        "config": {
            "model": "standardized pixel+HOG logistic regression",
            "roi_size": roi_size,
            "context_scale": context_scale,
            "cv_folds": folds,
            "c_grid": c_values,
            "seed": seed,
            "features": "24x24 intensity and 4x4x8 HOG-like descriptor"
            if roi_size == 24
            else "ROI intensity and 4x4x8 HOG-like descriptor",
            "uses_metadata_at_inference": False,
        },
        "selected_C": best_c,
        "cv_results": cv_records,
        "temperature": temperature,
        "validation_uncalibrated": evaluate(target[val_mask], val_uncalibrated),
        "validation_calibrated": evaluate(target[val_mask], val_calibrated),
        "test_uncalibrated": evaluate(target[test_mask], test_uncalibrated),
        "test_calibrated": evaluate(target[test_mask], test_calibrated),
        "majority_baseline_test": evaluate(
            target[test_mask], majority_probabilities
        ),
        "majority_class": GRADE_NAMES[majority_class],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    pd.DataFrame(cv_records).to_csv(out_dir / "cv_results.csv", index=False)

    prediction_frames = []
    for split_name, probabilities in (
        ("val", val_calibrated),
        ("test", test_calibrated),
    ):
        mask = split == split_name
        frame = rows.loc[
            mask,
            ["box_id", "case_id", "level", "side", "grade", "grade_name"],
        ].copy()
        frame["split"] = split_name
        frame["predicted_grade"] = probabilities.argmax(axis=1)
        frame["predicted_label"] = [
            GRADE_NAMES[int(value)] for value in frame["predicted_grade"]
        ]
        frame["confidence"] = probabilities.max(axis=1)
        for grade, grade_name in GRADE_NAMES.items():
            frame[f"prob_{grade_name.lower()}"] = probabilities[:, grade]
        prediction_frames.append(frame)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        out_dir / "predictions.csv", index=False
    )

    usable_boxes = rows.loc[rows["split"].isin(["train", "val", "test"])]
    split_info = {
        "eligible_cases": int(summary["counts"]["eligible_cases"]),
        "usable_boxes": int(len(usable_boxes)),
        "case_counts": summary["split"]["case_counts"],
        "seed": seed,
    }
    write_report(out_dir, summary, metrics, split_info)
    return metrics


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
        "--manifest-dir",
        type=Path,
        default=root / "artifacts/lss_manifest_v1",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "artifacts/lss_roi_baseline_v1",
    )
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--roi-size", type=int, default=24)
    parser.add_argument("--context-scale", type=float, default=1.5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--c-values",
        type=float,
        nargs="+",
        default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
    )
    args = parser.parse_args()

    metrics = run_baseline(
        zip_path=args.zip.resolve(),
        manifest_dir=args.manifest_dir.resolve(),
        out_dir=args.out_dir.resolve(),
        seed=args.seed,
        roi_size=args.roi_size,
        context_scale=args.context_scale,
        c_values=args.c_values,
        folds=args.folds,
    )
    print(
        json.dumps(
            {
                "selected_C": metrics["selected_C"],
                "temperature": metrics["temperature"],
                "test_calibrated": {
                    key: metrics["test_calibrated"][key]
                    for key in (
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                        "quadratic_weighted_kappa",
                        "macro_auroc_ovr",
                        "nll_log_loss",
                        "multiclass_brier_sum",
                        "ece_10bin",
                    )
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
