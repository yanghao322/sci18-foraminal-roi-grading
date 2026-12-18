#!/usr/bin/env python3
"""Compare ROI grading candidates without using the frozen test set for selection.

All hyperparameter selection uses patient-grouped cross-validation inside the
training split. The validation split is used once to choose between model
families. The test split is evaluated once only if the selected candidate beats
the original validation baseline by at least 0.01 macro-F1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from run_lss_roi_baseline import (  # noqa: E402
    GRADE_NAMES,
    LABELS,
    evaluate,
    extract_features,
    select_temperature,
    softmax,
)


class RegularizedOrdinalLogit(ClassifierMixin, BaseEstimator):
    """Proportional-odds ordinal logistic regression with L2 regularization.

    The optimization objective is:
        0.5 * ||beta||^2 + C * sum_i nll_i
    matching the regularization convention of scikit-learn LogisticRegression.
    """

    def __init__(self, C: float = 0.01, max_iter: int = 1000, tol: float = 1e-6):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def _unpack(params: np.ndarray, n_features: int):
        theta0 = params[0]
        theta1 = theta0 + np.exp(params[1])
        theta2 = theta1 + np.exp(params[2])
        return np.array([theta0, theta1, theta2]), params[3 : 3 + n_features]

    def _objective_and_gradient(self, params: np.ndarray, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        thresholds, beta = self._unpack(params, n_features)
        eta = X @ beta
        cumulative = expit(thresholds[None, :] - eta[:, None])
        cumulative = np.clip(cumulative, 1e-10, 1 - 1e-10)

        previous = np.column_stack(
            [np.zeros(n_samples), cumulative[:, 0], cumulative[:, 1]]
        )
        class_probabilities = np.column_stack(
            [
                cumulative[:, 0],
                cumulative[:, 1] - cumulative[:, 0],
                cumulative[:, 2] - cumulative[:, 1],
                1.0 - cumulative[:, 2],
            ]
        )
        class_probabilities = np.clip(class_probabilities, 1e-12, 1.0)
        row_idx = np.arange(n_samples)
        nll = -np.sum(np.log(class_probabilities[row_idx, y]))

        # Derivative of NLL with respect to each cumulative probability boundary.
        d_cumulative = np.zeros((n_samples, 3), dtype=np.float64)
        for boundary in range(3):
            belongs_lower = y == boundary
            belongs_upper = y == boundary + 1
            d_cumulative[belongs_lower, boundary] += (
                -1.0 / class_probabilities[belongs_lower, boundary]
            )
            d_cumulative[belongs_upper, boundary] += (
                1.0 / class_probabilities[belongs_upper, boundary + 1]
            )

        derivative_sigmoid = cumulative * (1.0 - cumulative)
        d_eta = -np.sum(d_cumulative * derivative_sigmoid, axis=1)
        d_thresholds = np.sum(d_cumulative * derivative_sigmoid, axis=0)
        d_beta = X.T @ d_eta

        exp_increment_1 = np.exp(params[1])
        exp_increment_2 = np.exp(params[2])
        d_raw = np.array(
            [
                np.sum(d_thresholds),
                (d_thresholds[1] + d_thresholds[2]) * exp_increment_1,
                d_thresholds[2] * exp_increment_2,
            ]
        )

        objective = 0.5 * np.dot(beta, beta) + self.C * nll
        gradient = np.concatenate([self.C * d_raw, beta + self.C * d_beta])
        return float(objective), gradient

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        if set(np.unique(y)) != set(range(len(LABELS))):
            raise ValueError("Ordinal model requires all four ordered classes in training.")

        cumulative_counts = np.array(
            [np.sum(y <= boundary) for boundary in range(3)], dtype=np.float64
        )
        initial_thresholds = np.log(
            (cumulative_counts + 0.5) / (len(y) - cumulative_counts + 0.5)
        )
        increments = np.diff(initial_thresholds)
        initial_params = np.concatenate(
            [
                np.array(
                    [
                        initial_thresholds[0],
                        np.log(max(increments[0], 1e-3)),
                        np.log(max(increments[1], 1e-3)),
                    ]
                ),
                np.zeros(X.shape[1]),
            ]
        )

        result = minimize(
            self._objective_and_gradient,
            initial_params,
            args=(X, y),
            method="L-BFGS-B",
            jac=True,
            bounds=[(None, None)] * 3 + [(None, None)] * X.shape[1],
            options={
                "maxiter": self.max_iter,
                "ftol": self.tol,
                "gtol": self.tol,
            },
        )
        if not result.success:
            raise RuntimeError(f"Ordinal logistic fit failed: {result.message}")

        self.thresholds_, self.coef_ = self._unpack(result.x, X.shape[1])
        self.optimization_result_ = {
            "success": bool(result.success),
            "iterations": int(result.nit),
            "objective": float(result.fun),
            "message": str(result.message),
        }
        self.classes_ = np.array(LABELS)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        eta = X @ self.coef_
        cumulative = expit(self.thresholds_[None, :] - eta[:, None])
        probabilities = np.column_stack(
            [
                cumulative[:, 0],
                cumulative[:, 1] - cumulative[:, 0],
                cumulative[:, 2] - cumulative[:, 1],
                1.0 - cumulative[:, 2],
            ]
        )
        probabilities = np.clip(probabilities, 0.0, None)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def make_model(family: str, params: dict, seed: int) -> Pipeline:
    if family == "multinomial_logreg":
        estimator = LogisticRegression(
            C=params["C"],
            class_weight=params["class_weight"],
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        )
    elif family == "ordinal_logit":
        estimator = RegularizedOrdinalLogit(C=params["C"])
    else:
        raise ValueError(f"Unknown family: {family}")
    return Pipeline([("scale", StandardScaler()), ("clf", estimator)])


def probability_logits(probabilities: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probabilities, 1e-12, 1.0))


def fit_temperature_from_probabilities(
    probabilities: np.ndarray, y_true: np.ndarray
) -> float:
    return select_temperature(probability_logits(probabilities), y_true)[0]


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(probability_logits(probabilities) / temperature)


def score_probabilities(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = probabilities.argmax(axis=1)
    return {
        "mean_macro_f1": float(
            f1_score(y_true, predicted, labels=LABELS, average="macro")
        ),
        "mean_balanced_accuracy": float(
            balanced_accuracy_score(y_true, predicted)
        ),
        "mean_log_loss": float(log_loss(y_true, probabilities, labels=LABELS)),
    }


def cross_validate_config(
    family: str,
    params: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[dict, np.ndarray]:
    probabilities = np.zeros((len(y), len(LABELS)), dtype=np.float64)
    fold_metrics = []
    for train_idx, valid_idx in splits:
        model = make_model(family, params, seed)
        model.fit(X[train_idx], y[train_idx])
        fold_probabilities = model.predict_proba(X[valid_idx])
        probabilities[valid_idx] = fold_probabilities
        fold_metrics.append(score_probabilities(y[valid_idx], fold_probabilities))

    record = {
        "family": family,
        **params,
        "cv_macro_f1": float(
            np.mean([row["mean_macro_f1"] for row in fold_metrics])
        ),
        "cv_balanced_accuracy": float(
            np.mean([row["mean_balanced_accuracy"] for row in fold_metrics])
        ),
        "cv_log_loss": float(
            np.mean([row["mean_log_loss"] for row in fold_metrics])
        ),
    }
    return record, probabilities


def select_development_models(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    folds: int,
) -> tuple[dict, list[dict]]:
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    )
    splits = list(splitter.split(X, y, groups))
    grid = {
        "multinomial_logreg": [
            {"C": c_value, "class_weight": class_weight}
            for c_value in (0.001, 0.003, 0.01, 0.03, 0.1)
            for class_weight in (None, "balanced")
        ],
        "ordinal_logit": [
            {"C": c_value} for c_value in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
        ],
    }

    all_records = []
    selected = {}
    for family, configs in grid.items():
        family_records = []
        family_oof = {}
        for params in configs:
            record, oof_probabilities = cross_validate_config(
                family, params, X, y, groups, splits, seed
            )
            family_records.append(record)
            family_oof[json.dumps(params, sort_keys=True)] = oof_probabilities
        all_records.extend(family_records)
        best = max(
            family_records,
            key=lambda row: (
                row["cv_macro_f1"],
                row["cv_balanced_accuracy"],
                -row["cv_log_loss"],
            ),
        )
        best_params = {
            key: best[key]
            for key in ("C", "class_weight")
            if key in best
        }
        best_oof = family_oof[json.dumps(best_params, sort_keys=True)]
        temperature = fit_temperature_from_probabilities(best_oof, y)
        selected[family] = {
            "params": best_params,
            "cv": best,
            "temperature": temperature,
        }
    return selected, all_records


def error_summary(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    metadata: pd.DataFrame,
) -> dict:
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predicted == y_true
    direction = np.where(
        predicted < y_true,
        "underpredicted",
        np.where(predicted > y_true, "overpredicted", "correct"),
    )

    def grouped(column: str) -> dict:
        result = {}
        for value, indices in metadata.groupby(column, sort=True).groups.items():
            idx = np.asarray(indices, dtype=int)
            result[str(value)] = {
                "n": int(len(idx)),
                "accuracy": float(correct[idx].mean()),
                "underpredicted": int(np.sum(direction[idx] == "underpredicted")),
                "overpredicted": int(np.sum(direction[idx] == "overpredicted")),
                "macro_f1": float(
                    f1_score(
                        y_true[idx],
                        predicted[idx],
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        return result

    matrix = np.zeros((4, 4), dtype=int)
    for true_value, predicted_value in zip(y_true, predicted, strict=True):
        matrix[int(true_value), int(predicted_value)] += 1

    per_true_class = {}
    for grade, grade_name in GRADE_NAMES.items():
        mask = y_true == grade
        per_true_class[grade_name] = {
            "n": int(mask.sum()),
            "recall": float(correct[mask].mean()) if mask.any() else None,
            "underpredicted": int(np.sum(direction[mask] == "underpredicted")),
            "overpredicted": int(np.sum(direction[mask] == "overpredicted")),
        }

    return {
        "n": int(len(y_true)),
        "accuracy": float(correct.mean()),
        "mean_confidence_correct": float(confidence[correct].mean())
        if correct.any()
        else None,
        "mean_confidence_wrong": float(confidence[~correct].mean())
        if (~correct).any()
        else None,
        "confusion_matrix": matrix.tolist(),
        "direction_counts": {
            "correct": int(np.sum(direction == "correct")),
            "underpredicted": int(np.sum(direction == "underpredicted")),
            "overpredicted": int(np.sum(direction == "overpredicted")),
        },
        "per_true_class": per_true_class,
        "by_level": grouped("level"),
        "by_side": grouped("side"),
        "by_case_max_grade": grouped("case_max_usable_label"),
    }


def validation_metrics(y: np.ndarray, probabilities: np.ndarray) -> dict:
    result = evaluate(y, probabilities)
    return {
        key: result[key]
        for key in (
            "n",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "quadratic_weighted_kappa",
            "macro_auroc_ovr",
            "nll_log_loss",
            "multiclass_brier_sum",
            "ece_10bin",
        )
    }


def write_report(
    out_dir: Path,
    baseline_metrics: dict,
    error_analysis: dict,
    selected_models: dict,
    validation_results: dict,
    selected_family: str | None,
    final_test: dict | None,
) -> None:
    baseline_val = baseline_metrics["validation_calibrated"]
    baseline_test = baseline_metrics["test_calibrated"]
    lines = [
        "# LSS MRI ROI 候选模型比较 v1",
        "",
        "## 冻结规则",
        "",
        "- 测试集不再参与特征、超参数、模型族或校准参数选择。",
        "- 超参数仅在训练集内按患者分组 5 折交叉验证选择。",
        "- 温度参数仅用训练集折外预测拟合；验证集决定是否替换原基线。",
        "- 仅当候选模型在验证集 Macro-F1 比原基线提高至少 0.01 时，才对新模型运行一次测试集评估。",
        "",
        "## 原基线验证集错误分析",
        "",
        f"- 验证集准确率 {error_analysis['accuracy']:.3f}；"
        f"正确/低估/高估分别为 {error_analysis['direction_counts']['correct']}/"
        f"{error_analysis['direction_counts']['underpredicted']}/"
        f"{error_analysis['direction_counts']['overpredicted']}。",
    ]
    for grade_name, values in error_analysis["per_true_class"].items():
        lines.append(
            f"- {grade_name}：n={values['n']}，召回率 {values['recall']:.3f}，"
            f"低估 {values['underpredicted']}，高估 {values['overpredicted']}。"
        )
    lines.extend(
        [
            f"- 错误框平均置信度 {error_analysis['mean_confidence_wrong']:.3f}，"
            f"正确框平均置信度 {error_analysis['mean_confidence_correct']:.3f}。",
            "",
            "## 训练集交叉验证与验证集比较",
            "",
            "| 模型族 | 选定参数 | CV Macro-F1 | 验证 Macro-F1 | 验证 Balanced acc. | 验证 NLL | 验证 ECE |",
            "|---|---|---:|---:|---:|---:|---:|",
            f"| 原基线 | C=0.003 | 0.494 | {baseline_val['macro_f1']:.3f} | "
            f"{baseline_val['balanced_accuracy']:.3f} | {baseline_val['nll_log_loss']:.3f} | "
            f"{baseline_val['ece_10bin']:.3f} |",
        ]
    )
    for family, values in validation_results.items():
        selected = selected_models[family]
        params_text = json.dumps(selected["params"], ensure_ascii=False)
        lines.append(
            f"| {family} | {params_text} | {selected['cv']['cv_macro_f1']:.3f} | "
            f"{values['macro_f1']:.3f} | {values['balanced_accuracy']:.3f} | "
            f"{values['nll_log_loss']:.3f} | {values['ece_10bin']:.3f} |"
        )
    lines.extend(["", "## 决策", ""])
    if selected_family is None:
        lines.extend(
            [
                "- 没有候选模型在验证集达到预定提升阈值，因此保留原基线。",
                "- 测试集未再次评估；原测试结果保持不变。",
            ]
        )
    else:
        selected_val = validation_results[selected_family]
        lines.append(
            f"- 选定模型：`{selected_family}`，验证集 Macro-F1 "
            f"{baseline_val['macro_f1']:.3f} → {selected_val['macro_f1']:.3f}。"
        )
        lines.append("- 该模型已对冻结测试集完成一次最终评估。")
        lines.append("")
        lines.extend(
            [
                "## 冻结测试集最终评估（仅一次）",
                "",
                "| 指标 | 原基线 | 新模型 |",
                "|---|---:|---:|",
            ]
        )
        for metric in (
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "quadratic_weighted_kappa",
            "macro_auroc_ovr",
            "nll_log_loss",
            "multiclass_brier_sum",
            "ece_10bin",
        ):
            lines.append(
                f"| {metric} | {baseline_test[metric]:.3f} | {final_test[metric]:.3f} |"
            )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 结果仍是人工提供边界框条件下的影像分级，不是端到端检测。",
            "- 不将影像学椎间孔狭窄等级解释为神经根刺激或穿刺并发症概率。",
            "- 单次测试结果不能替代外部验证。",
            "",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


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
        "--baseline-dir",
        type=Path,
        default=root / "artifacts/lss_roi_baseline_v1",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "artifacts/lss_roi_comparison_v1",
    )
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--roi-size", type=int, default=24)
    parser.add_argument("--context-scale", type=float, default=1.5)
    parser.add_argument("--advance-threshold", type=float, default=0.01)
    args = parser.parse_args()

    manifest_dir = args.manifest_dir.resolve()
    baseline_dir = args.baseline_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    label_df = pd.read_csv(manifest_dir / "label_manifest.csv", dtype={"case_id": str})
    split_df = pd.read_csv(
        manifest_dir / "patient_split.csv", dtype={"case_id": str}
    )
    baseline_metrics = json.loads(
        (baseline_dir / "metrics.json").read_text(encoding="utf-8")
    )
    baseline_predictions = pd.read_csv(
        baseline_dir / "predictions.csv", dtype={"case_id": str}
    )

    usable = label_df.loc[label_df["usable"].astype(bool)].copy()
    usable = usable.merge(
        split_df[["case_id", "split", "case_max_usable_label"]],
        on="case_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_patient"),
    )
    if not (usable["split"].fillna("") == usable["split_patient"].fillna("")).all():
        raise ValueError("Manifest split and patient split disagree.")
    usable["split"] = usable["split_patient"]
    usable["case_max_usable_label"] = usable["case_max_usable_label"].fillna("")

    # Analyze errors in the already-existing baseline validation predictions only.
    val_baseline = baseline_predictions.loc[
        baseline_predictions["split"] == "val"
    ].copy()
    val_metadata = val_baseline.merge(
        split_df[["case_id", "case_max_usable_label"]],
        on="case_id",
        how="left",
        validate="many_to_one",
    )
    val_probabilities_baseline = val_baseline[
        ["prob_normal", "prob_mild", "prob_moderate", "prob_severe"]
    ].to_numpy()
    error_analysis = error_summary(
        val_baseline["grade"].to_numpy(dtype=int),
        val_probabilities_baseline,
        val_metadata,
    )
    with (out_dir / "error_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(error_analysis, handle, ensure_ascii=False, indent=2)

    # Development features: train and validation only. The frozen test image rows are excluded.
    development_rows = usable.loc[usable["split"].isin(["train", "val"])].copy()
    development_features, development_metadata = extract_features(
        args.zip.resolve(),
        development_rows,
        output_size=args.roi_size,
        context_scale=args.context_scale,
    )
    development_target = development_metadata["grade"].to_numpy(dtype=int)
    development_split = development_metadata["split"].to_numpy()
    development_groups = development_metadata["case_id"].to_numpy()
    train_mask = development_split == "train"
    val_mask = development_split == "val"

    selected_models, cv_records = select_development_models(
        development_features[train_mask],
        development_target[train_mask],
        development_groups[train_mask],
        seed=args.seed,
        folds=args.folds,
    )
    pd.DataFrame(cv_records).to_csv(out_dir / "cv_grid.csv", index=False)

    validation_results = {}
    fitted_models = {}
    for family, selected in selected_models.items():
        model = make_model(family, selected["params"], args.seed)
        model.fit(
            development_features[train_mask], development_target[train_mask]
        )
        fitted_models[family] = model
        val_probabilities = model.predict_proba(development_features[val_mask])
        val_probabilities = apply_temperature(
            val_probabilities, selected["temperature"]
        )
        validation_results[family] = validation_metrics(
            development_target[val_mask], val_probabilities
        )

    selected_family = max(
        validation_results,
        key=lambda family: (
            validation_results[family]["macro_f1"],
            validation_results[family]["balanced_accuracy"],
            -validation_results[family]["nll_log_loss"],
        ),
    )
    baseline_validation_macro_f1 = baseline_metrics["validation_calibrated"][
        "macro_f1"
    ]
    improvement = (
        validation_results[selected_family]["macro_f1"]
        - baseline_validation_macro_f1
    )
    advance = improvement >= args.advance_threshold

    final_test = None
    if advance:
        # Frozen test rows are loaded and evaluated exactly once, after model selection.
        test_rows = usable.loc[usable["split"] == "test"].copy()
        test_features, test_metadata = extract_features(
            args.zip.resolve(),
            test_rows,
            output_size=args.roi_size,
            context_scale=args.context_scale,
        )
        winner = fitted_models[selected_family]
        test_probabilities = apply_temperature(
            winner.predict_proba(test_features),
            selected_models[selected_family]["temperature"],
        )
        final_test = validation_metrics(
            test_metadata["grade"].to_numpy(dtype=int), test_probabilities
        )
        prediction_frame = test_metadata[
            ["box_id", "case_id", "level", "side", "grade", "grade_name"]
        ].copy()
        prediction_frame["split"] = "test"
        prediction_frame["selected_family"] = selected_family
        prediction_frame["predicted_grade"] = test_probabilities.argmax(axis=1)
        prediction_frame["predicted_label"] = [
            GRADE_NAMES[int(value)]
            for value in prediction_frame["predicted_grade"]
        ]
        prediction_frame["confidence"] = test_probabilities.max(axis=1)
        for grade, grade_name in GRADE_NAMES.items():
            prediction_frame[f"prob_{grade_name.lower()}"] = test_probabilities[
                :, grade
            ]
        prediction_frame.to_csv(
            out_dir / "frozen_test_predictions.csv", index=False
        )
    else:
        selected_family = None

    decision = {
        "validation_baseline_macro_f1": baseline_validation_macro_f1,
        "validation_candidate_macro_f1": validation_results[
            max(
                validation_results,
                key=lambda family: validation_results[family]["macro_f1"],
            )
        ]["macro_f1"],
        "advance_threshold": args.advance_threshold,
        "advance": bool(advance),
        "selected_family": selected_family,
    }
    output = {
        "decision": decision,
        "selected_models": selected_models,
        "validation_results": validation_results,
        "final_test": final_test,
        "test_evaluated": bool(advance),
    }
    with (out_dir / "comparison_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    write_report(
        out_dir,
        baseline_metrics,
        error_analysis,
        selected_models,
        validation_results,
        selected_family,
        final_test,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
