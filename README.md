# SCI18 foraminal ROI grading release v1.0.0

This release accompanies the manuscript **“Manually Localized Foraminal ROI Grading on Lumbar MRI: A Reproducible Ordinal Logistic Baseline Evaluated on a Frozen Internal Test Set.”**

It contains the analysis scripts and derived, non-image outputs for four-grade classification within an expert-supplied lumbar foraminal bounding box. The release does **not** redistribute DICOM images, image crops, download caches, or other source data. Obtain LSS MRI AISSLab Version 4 directly from Mendeley Data under its own license:

https://doi.org/10.17632/rgb77xm3jf.4

## Scope and evidence boundary

- The task is Normal, Mild, Moderate, or Severe ROI grading after manual localization.
- The result is a transparent weak baseline, not an end-to-end detector.
- No external validation was performed.
- The current internal test set has already been evaluated and must not be reused for model selection or hyperparameter tuning.
- The outputs do not estimate nerve-root stimulation, needle safety, complication risk, or clinical benefit.

## Release contents

- `scripts/`: manifest construction, baseline fitting, ordinal model comparison, and final model freeze scripts.
- `artifacts/lss_manifest_v1/`: public-dataset manifest tables, fixed case partitions, and manifest report.
- `artifacts/lss_roi_baseline_v1/`: multinomial baseline cross-validation and test outputs.
- `artifacts/lss_roi_comparison_v1/`: candidate comparison results and frozen test predictions.
- `artifacts/lss_roi_final_v1/`: serialized final model, case-clustered bootstrap metrics, and descriptive subgroup metrics.
- `MODEL_CARD.md`: model description, performance, use boundary, and artifact hash.
- `CITATION.cff`: citation metadata for this release.
- `requirements.txt`: versions used for the archived run.
- `LICENSE`: MIT license for the analysis code.
- `DERIVED_DATA_LICENSE.md`: CC BY 4.0 terms for derived outputs and the model.

Local absolute-path fields from the original working-area model card and manifest summary were excluded and replaced by this path-independent model card. The scientific scripts and numeric outputs are otherwise preserved from the frozen analysis.

## Reproduction

1. Use Python 3.13.12 and install the pinned environment:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Download LSS MRI AISSLab Version 4 from the DOI above and save the archive at:

   ```text
   data/raw/LSS_MRI_AISSLab_V4/LSS MRI AISSLab Dataset_V0.2.zip
   ```

   The audited archive size was 2,035,587,816 bytes and its SHA-256 was:

   ```text
   592a294f93d575a16bccc2681c793eb1cfc6679fa2746ac50cbc8970f806b4b1
   ```

3. Rebuild the manifest and fixed split:

   ```bash
   python scripts/build_lss_manifest.py \
     --zip "data/raw/LSS_MRI_AISSLab_V4/LSS MRI AISSLab Dataset_V0.2.zip" \
     --out-dir artifacts/lss_manifest_v1 \
     --seed 20261218
   ```

4. Rebuild the retained multinomial baseline:

   ```bash
   python scripts/run_lss_roi_baseline.py \
     --zip "data/raw/LSS_MRI_AISSLab_V4/LSS MRI AISSLab Dataset_V0.2.zip" \
     --manifest-dir artifacts/lss_manifest_v1 \
     --out-dir artifacts/lss_roi_baseline_v1 \
     --seed 20261218 \
     --roi-size 24 \
     --context-scale 1.5 \
     --folds 5
   ```

5. Rebuild the model comparison:

   ```bash
   python scripts/compare_lss_roi_candidates.py \
     --zip "data/raw/LSS_MRI_AISSLab_V4/LSS MRI AISSLab Dataset_V0.2.zip" \
     --manifest-dir artifacts/lss_manifest_v1 \
     --baseline-dir artifacts/lss_roi_baseline_v1 \
     --out-dir artifacts/lss_roi_comparison_v1 \
     --seed 20261218 \
     --folds 5 \
     --roi-size 24 \
     --context-scale 1.5 \
     --advance-threshold 0.01
   ```

6. Rebuild the frozen final model and 2,000 case-clustered bootstrap intervals:

   ```bash
   python scripts/finalize_lss_roi_model.py \
     --zip "data/raw/LSS_MRI_AISSLab_V4/LSS MRI AISSLab Dataset_V0.2.zip" \
     --manifest-dir artifacts/lss_manifest_v1 \
     --comparison-dir artifacts/lss_roi_comparison_v1 \
     --out-dir artifacts/lss_roi_final_v1 \
     --seed 20261218 \
     --folds 5 \
     --bootstrap-samples 2000
   ```

## Loading the model

The serialized model uses a custom estimator defined in `scripts/compare_lss_roi_candidates.py`. Add the release `scripts/` directory to `PYTHONPATH` before loading `artifacts/lss_roi_final_v1/model.joblib`. Package versions should match `requirements.txt`, especially the scikit-learn version, when reproducing or unpickling the model.

## Reproducibility notes

- Random seed: `20261218`.
- Case-level split: 281 training, 94 validation, and 93 test cases.
- Frozen test observations: 586 ROIs.
- The final ordinal model was fitted on the training set only.
- The validation set selected the ordinal candidate; selected hyperparameters and temperature were then frozen before final test reporting.
- The multinomial baseline had already been evaluated on the same internal test set. The manuscript discloses this reuse and does not describe the test set as untouched for both model families.

## Licensing

Analysis code is released under the MIT License. Derived numeric outputs, tables, documentation, and the serialized model are released under CC BY 4.0 to the extent permitted by applicable law. Source images and source annotations remain governed by the LSS MRI AISSLab dataset license and are not included in this release.
