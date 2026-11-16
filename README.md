# Week 9: GRAPE Imputation on Concrete

This repository compares GRAPE imputation settings on the eight input features
of the Concrete Compressive Strength dataset. Model selection uses five-fold
cross-validation inside Train, followed by fresh all-Train refits and one final
independent Test evaluation per missing rate.

**Final executed notebook:** [AILAB_w9_v5_final.ipynb](results/AILAB_w9_v5_final.ipynb)

**Final score: +25.8296% average MAE gain** over the strongest Mean/Median
baseline across the five missing rates. GRAPE improves on both baselines at
four rates; the 90% condition has a negative gain and remains in the average.

## Repository contents

```text
README.md
results/
  AILAB_w9_v1.ipynb
  AILAB_w9_v2.ipynb
  AILAB_w9_v3.ipynb
  AILAB_w9_v4.ipynb
  AILAB_w9_v5.ipynb
  AILAB_w9_v5_final.ipynb
  validation_comparison.md
  final_test_report.md
  figures/
    cv_selected_metrics.jpg
    final_test_metrics.jpg
scripts/
  AILAB_w9.ipynb
  AILAB_w9_v1.ipynb
  AILAB_w9_v2.ipynb
  AILAB_w9_v3.ipynb
  AILAB_w9_v4.ipynb
  AILAB_w9_v5.ipynb
  AILAB_w9_v2_save_fix.py
  AILAB_w9_v5_restore_session.py
```

`scripts/` contains the original course notebook and unexecuted experiment
sources. Its original notebook has the same cell sources as the upstream
`AILAB_w9_updated.ipynb`. `results/` contains the executed CV archives and the
final notebook. The final report is also available as
[a standalone English analysis](results/final_test_report.md). The comparison
document and notebook discussions contain the detailed experiment history.

## Fixed evaluation protocol

- Data: 1,030 rows and eight input features; the original compressive-strength
  target is excluded.
- Seed 42 reserves 206 rows (20%) as independent Test. The remaining 824 rows
  form five fixed row folds: four folds of 165 rows and one of 164.
- Missing rates are 10%, 30%, 50%, 70%, and 90%, using fixed nested per-feature
  masks shared by all methods. Actual partition-level rates may differ slightly.
- Each CV fold fits normalization and Mean/Median statistics on observed cells
  of its four training folds only. Hidden validation cells provide metrics and
  checkpoint selection, never training edges or gradient targets.
- Observed validation/Test cells may supply graph context at inference.
  Hidden targets never become graph edges or observed node features.
- Each missing rate selects the setting with the lowest five-fold mean MAE;
  exact ties use mean RMSE, then declaration order. The final epoch count is the
  rounded median of that setting's five selected epochs.
- Each final model and optimizer is reinitialized and fitted on all 824 Train
  rows for that fixed duration. Normalization and baseline statistics are
  fitted anew on all-Train observed cells. Test does not control early stopping.
- RMSE and MAE use the prescribed Train-fitted min-max coordinates. They are
  normalized errors, not errors in physical units.

The notebooks download unchanged official GRAPE source at commit
`0ea0c59272a977d0184a8fd95178f68211455ef5`, verify file hashes, and use the
upstream EGraphSage/GNNStack and MLPNet implementations.

## CV comparison across versions

| Version | Comparison records | Unique fits represented | New fits in that run | Selected five-rate CV MAE gain |
|---|---:|---:|---:|---:|
| [v1](results/AILAB_w9_v1.ipynb) | 150 | 150 | 150 | +10.329% |
| [v2](results/AILAB_w9_v2.ipynb) | 225 | 215 | 140 | +21.555% |
| [v3](results/AILAB_w9_v3.ipynb) | 230 | 230 | 130 | +24.826% |
| [v4](results/AILAB_w9_v4.ipynb) | 230 | 230 | 100 | +26.066% |
| [v5](results/AILAB_w9_v5.ipynb) | 175 | 175 | 70 | **+26.855%** |

Counts include reused verified reference fits. v2 has ten alias records for
identical effective settings. Later versions apply some additional settings to
selected rates only, always completing all five folds for each evaluated rate.
Unique-fit counts are per-version coverage, not globally distinct cumulative
training runs. CV gains use baseline fold-mean MAEs and are selection estimates,
not independent Test scores.

| Missing rate | v1 selected MAE | v2 | v3 | v4 | v5 |
|---|---:|---:|---:|---:|---:|
| 10% | 0.128415 | 0.079195 | 0.067748 | 0.064123 | 0.060947 |
| 30% | 0.151146 | 0.122671 | 0.109760 | 0.102852 | 0.100409 |
| 50% | 0.165855 | 0.146807 | 0.142186 | 0.141777 | 0.141777 |
| 70% | 0.177553 | 0.174532 | 0.174532 | 0.174532 | 0.174532 |
| 90% | 0.197169 | 0.196775 | 0.196775 | 0.196775 | 0.195182 |

The main improvements came from loss on temporarily dropped observed cells,
longer training at lower missingness, and observed-value/mask node features.
Wide models and decoder context helped selected conditions. Removing embedding
normalization, the tested StepLR, feature-balanced sparse loss, median-residual
initialization/shrinkage, and four-mask loss averaging did not improve the final
selected score. Higher edge keep was useful at 90% for the observed-node model,
but was not consistently beneficial elsewhere.

![Selected GRAPE CV RMSE and MAE, mean and sample SD](results/figures/cv_selected_metrics.jpg)

See [the full version comparison](results/validation_comparison.md) for settings,
fold-level trade-offs, failed experiments, and display-precision caveats.

## Frozen v5 choices and final Test

| Missing rate | Selected GRAPE | Refit epochs | Node/edge dimension | Edge keep |
|---|---|---:|---:|---:|
| 10% | V5_observed_long4800 | 4470 | 64/64 | 0.70 |
| 30% | V5_wide_long4000 | 3857 | 128/128 | 0.70 |
| 50% | V4_message3_decoder | 1300 | 64/64 | 0.70 |
| 70% | V2_smoothL1 | 362 | 64/64 | 0.70 |
| 90% | V5_sparse_keep90 | 131 | 64/64 | 0.90 |

All selected models use three EGraphSage layers, embedding L2 normalization,
Adam at 0.001, no weight decay or extra model dropout, and one mask per update.
The 70% model uses dropped Smooth-L1 (beta=0.03); the others use dropped MAE.
The 50% model uses edge mode 3 plus observed decoder context, while the others
use mode 1. All except the 70% model use observed-value/mask node features.

| Missing rate | GRAPE Test RMSE | GRAPE Test MAE | Mean MAE | Median MAE | MAE gain vs best baseline |
|---|---:|---:|---:|---:|---:|
| 10% | 0.090295 | 0.053856 | 0.177025 | 0.172186 | +68.722343% |
| 30% | 0.175987 | 0.104576 | 0.186482 | 0.185078 | +43.496272% |
| 50% | 0.219126 | 0.155286 | 0.192870 | 0.189242 | +17.942872% |
| 70% | 0.242017 | 0.182813 | 0.190292 | 0.185947 | +1.685685% |
| 90% | 0.280577 | 0.198631 | 0.200400 | 0.193411 | -2.698950% |

**Average of the five percentage gains: +25.8296%.** Median is the strongest
MAE baseline at every rate. The 90% negative gain is neither clipped nor omitted.
Values in the table are rounded; the final score comes from the recorded
unrounded evaluation. It is not a hidden-cell-count-weighted average.

![Independent Test RMSE and MAE](results/figures/final_test_metrics.jpg)

The 90% model still beats Mean in MAE but loses to Median. GRAPE also has worse
RMSE than Mean at 70% and than both baselines at 90%. The lower-missingness gains
therefore coexist with clear limitations at high missing rates. The CV-to-Test score
decrease is about 1.03 percentage points. Different held-out rows and permitted
normalization fits limit causal interpretations of CV/Test error differences.
No setting was changed after seeing Test.

## Reading and reproducing the archive

1. Open the final executed notebook to inspect the complete CV/refit/Test
   outputs and Results Report. It includes one recorded final Test evaluation.
2. For Train-only reproduction, use `scripts/AILAB_w9_v5.ipynb` through section
   4.6. Set the kernel working directory to the repository root if you want
   relative artifacts under `results/grape_w9_v5/`.
3. After a restart, run setup/definitions above the section 4.3 CV loop and use
   `scripts/AILAB_w9_v5_restore_session.py` to recover saved choices. From the
   repository root, the command is `%run -i scripts/AILAB_w9_v5_restore_session.py`.
   The recorded final notebook used the helper beside the notebook in its
   original execution directory. Existing Test results are restored without
   prediction. Final Test is not a tuning tool.
4. The figure helper embeds compact JPEGs to reduce notebook save payloads while
   keeping detailed PNGs in runtime artifacts. `AILAB_w9_v2_save_fix.py` is the
   historical rendering repair; newer source notebooks include it directly.

Recorded environment: Python 3.12.8, NumPy 2.2.2, pandas 2.3.3, PyTorch
2.6.0+cu124, PyG 2.7.0, torch-scatter 2.1.2+pt26cu124; actual computation used
CPU with two threads. Dependency cells install requirements and fetch original
source/data. Verified reference-cache reuse requires matching protocol/settings
and environment; otherwise references are trained afresh. The final notebook's
execution counters span a kernel restart, so they are not globally increasing.

Runtime checkpoints and detailed CSVs were generated in the execution
environment and are not included in this uploaded archive. The two JPEG files
are byte-for-byte exports of figures already embedded in the final notebook.
The notebook code, original evaluation cell, saved outputs, and team-member
placeholders were preserved when preparing the report. Course submission uses
the executed notebook according to the assignment's naming requirements.

## References

- [Official GRAPE source](https://github.com/maxiaoba/GRAPE)
- [Handling Missing Data with Graph Representation Learning](https://snap.stanford.edu/grape/), NeurIPS 2020
- [UCI Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)

The upstream GRAPE MIT license text is retained in the notebooks.
