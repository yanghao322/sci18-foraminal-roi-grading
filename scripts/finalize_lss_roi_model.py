#!/usr/bin/env python3
"""Freeze the selected ordinal ROI model and describe its frozen test predictions.

This script does not select a model or tune hyperparameters. It reconstructs the
already-selected train-only model, verifies exact reproduction of the frozen
test predictions, serializes the model, and performs descriptive cluster
bootstrap and subgroup analyses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    roc_auc_score,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from compare_lss_roi_candidates import (  # noqa: E402
    apply_temperature,
    fit_temperature_from_probabilities,
    make_model,
)
from run_lss_roi_baseline import (  # noqa: E402
    GRADE_NAMES,
    LABELS,
    calibration_error,
    evaluate,
    extract_features,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def compact_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = probabilities.argmax(axis=1)
    one_hot = np.eye(len(LABELS))[y_true]
    ece, _ = calibration_error(y_true, probabilities)
    try:
        auroc = float(
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=LABELS,
            )
        )
    except ValueError:
        auroc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "macro_f1": float(
            f1_score(y_true, predicted, labels=LABELS, average="macro")
        ),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, predicted, weights="quadratic", labels=LABELS)
        ),
        "macro_auroc_ovr": auroc,
        "nll_log_loss": float(log_loss(y_true, probabilities, labels=LABELS)),
        "multiclass_brier_sum": float(
            np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
        ),
        "ece_10bin": float(ece),
    }


def cluster_bootstrap(
    predictions: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> dict:
    y_true = predictions["grade"].to_numpy(dtype=int)
    probabilities = predictions[
        ["prob_normal", "prob_mild", "prob_moderate", "prob_severe"]
    ].to_numpy(dtype=float)
    cases = sorted(predictions["case_id"].unique())
    case_indices = {
        case_id: predictions.index[
            predictions["case_id"] == case_id
        ].to_numpy(dtype=int)
        for case_id in cases
    }
    rng = np.random.default_rng(seed)
    metric_keys = (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "quadratic_weighted_kappa",
        "macro_auroc_ovr",
        "nll_log_loss",
        "multiclass_brier_sum",
        "ece_10bin",
    )
    samples = {key: [] for key in metric_keys}

    for _ in range(n_bootstrap):
        sampled_cases = rng.choice(cases, size=len(cases), replace=True)
        indices = np.concatenate([case_indices[case_id] for case_id in sampled_cases])
        metrics = compact_metrics(y_true[indices], probabilities[indices])
        for key, value in metrics.items():
            if np.isfinite(value):
                samples[key].append(float(value))

    intervals = {}
    for key, values in samples.items():
        intervals[key] = {
            "point_estimate": float(
                compact_metrics(y_true, probabilities)[key]
            ),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
            "valid_resamples": int(len(values)),
        }
    return {
        "method": "patient-cluster percentile bootstrap",
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "n_cases": len(cases),
        "n_boxes": len(predictions),
        "intervals": intervals,
    }


def subgroup_metrics(
    predictions: pd.DataFrame,
    column: str,
) -> dict:
    result = {}
    y_all = predictions["grade"].to_numpy(dtype=int)
    probabilities_all = predictions[
        ["prob_normal", "prob_mild", "prob_moderate", "prob_severe"]
    ].to_numpy(dtype=float)
    for value, group in predictions.groupby(column, sort=True):
        indices = group.index.to_numpy(dtype=int)
        y_true = y_all[indices]
        probabilities = probabilities_all[indices]
        predicted = probabilities.argmax(axis=1)
        present_labels = [label for label in LABELS if np.any(y_true == label)]
        ece, _ = calibration_error(y_true, probabilities)
        per_grade = {}
        for grade, grade_name in GRADE_NAMES.items():
            mask = y_true == grade
            per_grade[grade_name] = {
                "n": int(mask.sum()),
                "recall": float(np.mean(predicted[mask] == grade))
                if mask.any()
                else None,
                "underpredicted": int(np.sum(predicted[mask] < grade))
                if mask.any()
                else 0,
                "overpredicted": int(np.sum(predicted[mask] > grade))
                if mask.any()
                else 0,
            }
        result[str(value)] = {
            "n_cases": int(group["case_id"].nunique()),
            "n_boxes": int(len(group)),
            "accuracy": float(accuracy_score(y_true, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
            "macro_f1_present_classes": float(
                f1_score(
                    y_true,
                    predicted,
                    labels=present_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "ece_10bin": float(ece),
            "per_true_grade": per_grade,
        }
    return result


def model_card_markdown(
    metadata: dict,
    metrics: dict,
    bootstrap: dict,
    subgroups: dict,
) -> str:
    lines = [
        "# LSS MRI ROI 最终模型卡 v1",
        "",
        "## 模型身份",
        "",
        "- 模型：比例优势序数 Logistic 回归（proportional-odds ordinal logistic）。",
        "- 任务：在人工提供的椎间孔边界框内进行 Normal / Mild / Moderate / Severe 四级分类。",
        "- 训练集：281 个病例、1,813 个 ROI；未使用验证集或测试集重新拟合。",
        "- 特征：24×24 对比度归一化 ROI 灰度图 + 4×4 单元、8 方向 HOG 类特征。",
        "- 正则参数：C=0.01；温度参数仅由训练集患者分组交叉验证折外预测得到。",
        f"- 温度：{metadata['temperature']:.6f}。",
        "",
        "## 冻结测试集总体表现",
        "",
        "测试集为 93 个病例、586 个 ROI；以下指标只作描述，区间来自按病例聚类的 bootstrap。",
        "",
        "| 指标 | 点估计 | 95% CI |",
        "|---|---:|---:|",
    ]
    labels = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "macro_f1": "Macro-F1",
        "quadratic_weighted_kappa": "QWK",
        "macro_auroc_ovr": "Macro AUROC",
        "nll_log_loss": "NLL",
        "multiclass_brier_sum": "Brier(sum)",
        "ece_10bin": "ECE",
    }
    for key, label in labels.items():
        interval = bootstrap["intervals"][key]
        lines.append(
            f"| {label} | {interval['point_estimate']:.3f} | "
            f"{interval['ci95_low']:.3f}–{interval['ci95_high']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 冻结测试集亚组描述",
            "",
            "- 节段亚组（Accuracy / Balanced accuracy）：",
        ]
    )
    for name, values in subgroups["by_level"].items():
        lines.append(
            f"  - {name}：{values['accuracy']:.3f} / "
            f"{values['balanced_accuracy']:.3f}（{values['n_cases']} 例，"
            f"{values['n_boxes']} 框）"
        )
    lines.append("- 侧别亚组（Accuracy / Balanced accuracy）：")
    for name, values in subgroups["by_side"].items():
        label = "左侧" if name == "L" else "右侧"
        lines.append(
            f"  - {label}：{values['accuracy']:.3f} / "
            f"{values['balanced_accuracy']:.3f}（{values['n_cases']} 例，"
            f"{values['n_boxes']} 框）"
        )
    lines.append("- 病例最高等级亚组（Accuracy / Balanced accuracy）：")
    for name, values in subgroups["by_case_max_grade"].items():
        lines.append(
            f"  - {name}：{values['accuracy']:.3f} / "
            f"{values['balanced_accuracy']:.3f}（{values['n_cases']} 例，"
            f"{values['n_boxes']} 框）"
        )

    lines.extend(
        [
            "",
            "## 使用边界",
            "",
            "- 模型输入依赖人工提供的边界框，不是端到端检测器。",
            "- 只表示影像学椎间孔狭窄分级，不能解释为神经根刺激、穿刺安全或临床获益概率。",
            "- 训练、验证和测试来自同一公开数据集；当前没有外部验证。",
            "- 当前测试集已被原基线和序数模型评估，不能再次用于挑选模型或调参。",
            "",
            "## 可复现性",
            "",
            f"- 模型文件：`{metadata['files']['model_joblib']}`。",
            f"- 模型 SHA-256：`{metadata['hashes']['model_joblib']}`。",
            f"- 特征配置：ROI 扩展系数 {metadata['feature_config']['context_scale']}，"
            f"尺寸 {metadata['feature_config']['roi_size']}。",
            "- 加载模型前需将项目 `scripts/` 加入 Python 模块路径，因为自定义序数估计器位于 "
            "`compare_lss_roi_candidates.py`。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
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
        "--comparison-dir",
        type=Path,
        default=root / "artifacts/lss_roi_comparison_v1",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "artifacts/lss_roi_final_v1",
    )
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()

    manifest_dir = args.manifest_dir.resolve()
    comparison_dir = args.comparison_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_label = pd.read_csv(
        manifest_dir / "label_manifest.csv", dtype={"case_id": str}
    )
    split_df = pd.read_csv(
        manifest_dir / "patient_split.csv", dtype={"case_id": str}
    )
    comparison_summary = json.loads(
        (comparison_dir / "comparison_summary.json").read_text(encoding="utf-8")
    )
    frozen_predictions = pd.read_csv(
        comparison_dir / "frozen_test_predictions.csv", dtype={"case_id": str}
    )

    selected = comparison_summary["selected_models"]["ordinal_logit"]
    if comparison_summary["decision"]["selected_family"] != "ordinal_logit":
        raise ValueError("Comparison artifacts do not identify ordinal_logit as selected.")
    if not comparison_summary["test_evaluated"]:
        raise ValueError("No frozen test predictions exist for finalization.")

    usable = manifest_label.loc[manifest_label["usable"].astype(bool)].copy()
    usable["split"] = usable["case_id"].map(
        dict(zip(split_df["case_id"], split_df["split"], strict=True))
    )
    if usable["split"].isna().any():
        raise ValueError("Usable ROI is missing patient-level split.")

    train_rows = usable.loc[usable["split"] == "train"].copy()
    train_features, train_metadata = extract_features(
        args.zip.resolve(),
        train_rows,
        output_size=24,
        context_scale=1.5,
    )
    train_target = train_metadata["grade"].to_numpy(dtype=int)
    train_groups = train_metadata["case_id"].to_numpy()

    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    oof = np.zeros((len(train_target), len(LABELS)), dtype=float)
    splits = list(
        splitter.split(train_features, train_target, train_groups)
    )
    for fit_idx, valid_idx in splits:
        fold_model = make_model(
            "ordinal_logit", {"C": selected["params"]["C"]}, args.seed
        )
        fold_model.fit(train_features[fit_idx], train_target[fit_idx])
        oof[valid_idx] = fold_model.predict_proba(train_features[valid_idx])
    temperature = fit_temperature_from_probabilities(oof, train_target)

    final_model = make_model(
        "ordinal_logit", {"C": selected["params"]["C"]}, args.seed
    )
    final_model.fit(train_features, train_target)

    # Reproduce the existing frozen test predictions; no new model selection is performed.
    test_rows = usable.loc[usable["split"] == "test"].copy()
    test_features, test_metadata = extract_features(
        args.zip.resolve(),
        test_rows,
        output_size=24,
        context_scale=1.5,
    )
    reproduced_probabilities = apply_temperature(
        final_model.predict_proba(test_features), temperature
    )
    reproduced = test_metadata[
        ["box_id", "case_id", "grade"]
    ].copy()
    reproduced["predicted_grade"] = reproduced_probabilities.argmax(axis=1)
    for grade, grade_name in GRADE_NAMES.items():
        reproduced[f"prob_{grade_name.lower()}"] = reproduced_probabilities[:, grade]

    probability_columns = [
        "prob_normal",
        "prob_mild",
        "prob_moderate",
        "prob_severe",
    ]
    comparison = frozen_predictions[
        ["box_id", "predicted_grade"] + probability_columns
    ].merge(
        reproduced[["box_id", "predicted_grade"] + probability_columns],
        on="box_id",
        how="inner",
        suffixes=("_frozen", "_reproduced"),
        validate="one_to_one",
    )
    if len(comparison) != len(frozen_predictions):
        raise ValueError("Reproduced predictions do not match all frozen test boxes.")
    probability_difference = np.max(
        np.abs(
            comparison[[f"{column}_frozen" for column in probability_columns]].to_numpy()
            - comparison[
                [f"{column}_reproduced" for column in probability_columns]
            ].to_numpy()
        )
    )
    exact_labels = bool(
        (
            comparison["predicted_grade_frozen"]
            == comparison["predicted_grade_reproduced"]
        ).all()
    )
    if not exact_labels or probability_difference > 1e-12:
        raise ValueError(
            f"Frozen prediction reproduction failed: labels={exact_labels}, "
            f"max_probability_difference={probability_difference}"
        )

    model_bundle = {
        "model_name": "proportional_odds_ordinal_logit",
        "pipeline": final_model,
        "temperature": float(temperature),
        "classes": LABELS,
        "feature_config": {
            "roi_size": 24,
            "context_scale": 1.5,
            "intensity": "1st-99th percentile clipped grayscale",
            "descriptor": "24x24 intensity + 4x4 cells x 8 orientation HOG-like features",
        },
        "training": {
            "split": "train",
            "n_cases": int(train_metadata["case_id"].nunique()),
            "n_boxes": int(len(train_metadata)),
            "ordinal_C": float(selected["params"]["C"]),
            "cv_folds": args.folds,
            "seed": args.seed,
        },
    }
    model_path = out_dir / "model.joblib"
    joblib.dump(model_bundle, model_path, compress=3)

    # Reload the serialized object and verify it again.
    reloaded = joblib.load(model_path)
    reloaded_probabilities = apply_temperature(
        reloaded["pipeline"].predict_proba(test_features),
        reloaded["temperature"],
    )
    reload_difference = float(
        np.max(np.abs(reloaded_probabilities - reproduced_probabilities))
    )
    if reload_difference > 1e-12:
        raise ValueError(f"Serialized model reload mismatch: {reload_difference}")

    metrics = evaluate(
        frozen_predictions["grade"].to_numpy(dtype=int),
        frozen_predictions[probability_columns].to_numpy(dtype=float),
    )
    bootstrap = cluster_bootstrap(
        frozen_predictions, args.bootstrap_samples, args.seed
    )
    joined = frozen_predictions.reset_index(drop=True).merge(
        split_df[["case_id", "case_max_usable_label"]],
        on="case_id",
        how="left",
        validate="many_to_one",
    )
    subgroups = {
        "by_level": subgroup_metrics(joined, "level"),
        "by_side": subgroup_metrics(joined, "side"),
        "by_case_max_grade": subgroup_metrics(
            joined, "case_max_usable_label"
        ),
    }
    reproduction = {
        "matches_existing_frozen_predictions": True,
        "exact_predicted_labels": exact_labels,
        "max_absolute_probability_difference": probability_difference,
        "serialized_model_reload_max_absolute_difference": reload_difference,
        "temperature_comparison_to_previous_run": {
            "previous": comparison_summary["selected_models"]["ordinal_logit"][
                "temperature"
            ],
            "recomputed": float(temperature),
            "absolute_difference": float(
                abs(
                    temperature
                    - comparison_summary["selected_models"]["ordinal_logit"][
                        "temperature"
                    ]
                )
            ),
        },
    }
    metadata = {
        "model_name": "proportional_odds_ordinal_logit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_cases": int(train_metadata["case_id"].nunique()),
        "training_boxes": int(len(train_metadata)),
        "ordinal_C": float(selected["params"]["C"]),
        "temperature": float(temperature),
        "feature_config": model_bundle["feature_config"],
        "files": {
            "model_joblib": str(model_path),
            "frozen_test_predictions": str(
                comparison_dir / "frozen_test_predictions.csv"
            ),
        },
        "hashes": {
            "model_joblib": sha256_file(model_path),
            "manifest_label_manifest": sha256_file(
                manifest_dir / "label_manifest.csv"
            ),
            "manifest_patient_split": sha256_file(
                manifest_dir / "patient_split.csv"
            ),
            "frozen_test_predictions": sha256_file(
                comparison_dir / "frozen_test_predictions.csv"
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "reproduction": reproduction,
    }
    with (out_dir / "model_card.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    with (out_dir / "frozen_test_metrics_with_ci.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {"point_metrics": metrics, "cluster_bootstrap": bootstrap},
            handle,
            ensure_ascii=False,
            indent=2,
        )
    with (out_dir / "subgroup_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(subgroups, handle, ensure_ascii=False, indent=2)
    (out_dir / "model_card.md").write_text(
        model_card_markdown(metadata, metrics, bootstrap, subgroups),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "model": str(model_path),
                "model_sha256": metadata["hashes"]["model_joblib"],
                "temperature": float(temperature),
                "frozen_prediction_reproduction": reproduction,
                "test_metrics": {
                    key: bootstrap["intervals"][key]
                    for key in (
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                        "macro_auroc_ovr",
                        "nll_log_loss",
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
