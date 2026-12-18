# Model card: LSS MRI foraminal ROI ordinal baseline v1.0.0

## Model identity

- Model: L2-regularized proportional-odds cumulative-logit regression.
- Task: four-grade classification (Normal, Mild, Moderate, Severe) within an expert-supplied lumbar foraminal bounding box.
- Training data: 281 cases and 1,813 ROIs.
- Validation data: 94 cases and 579 ROIs.
- Frozen internal test data: 93 cases and 586 ROIs.
- Features: a contrast-normalized 24 × 24 grayscale ROI crop concatenated with HOG-like features computed over 4 × 4 nonoverlapping cells and eight unsigned orientation bins.
- ROI context scale: 1.5 times the larger bounding-box dimension, centered on the box.
- Regularization: C = 0.01.
- Temperature: 1.148733, fitted from training-only case-grouped out-of-fold predictions.
- Model SHA-256: `f594f0e22a8979d56fa8f5f92cafdd52c9a7aecac2abc55570ce6b6c1b5978dc`.

## Frozen internal test performance

All intervals are 95% case-clustered bootstrap intervals from 2,000 resamples.

| Metric | Estimate | 95% CI |
|---|---:|---:|
| Accuracy | 0.718 | 0.673–0.764 |
| Balanced accuracy | 0.491 | 0.436–0.548 |
| Macro-F1 | 0.508 | 0.447–0.566 |
| Quadratic weighted kappa | 0.682 | 0.608–0.744 |
| One-vs-rest Macro AUROC | 0.852 | 0.826–0.877 |
| Negative log-likelihood | 0.684 | 0.600–0.766 |
| Summed multiclass Brier score | 0.369 | 0.322–0.415 |
| Expected calibration error, 10 bins | 0.033 | 0.024–0.071 |

## Grade-specific recall

| Grade | Recall |
|---|---:|
| Normal | 0.889 |
| Mild | 0.370 |
| Moderate | 0.306 |
| Severe | 0.400 |

## Intended use

The model is intended for methodological evaluation and reproducibility research on manually localized foraminal ROIs in this public dataset. It may be used to examine case-clustered uncertainty, class imbalance, ordinal modelling trade-offs, and the difference between overall accuracy and class-balanced performance.

## Use boundary

- The model is not an end-to-end detector and requires a supplied bounding box.
- It was not externally validated.
- It does not estimate nerve-root stimulation, safe needle passage, complication probability, or clinical benefit.
- It must not be used for clinical decisions.
- The frozen internal test set must not be reused to choose a new model or tune hyperparameters.
- The ordinal model reduced Severe recall relative to the retained baseline (0.400 versus 0.450); the model is not uniformly superior.

## License

The serialized model is released under CC BY 4.0 to the extent permitted by applicable law. Source images and annotations are not redistributed.
