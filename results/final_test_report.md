# Final independent Test report

The executed record is [AILAB_w9_v5_final.ipynb](AILAB_w9_v5_final.ipynb).
The frozen v5 models achieved **+25.8296% average MAE gain** over the strongest
Mean/Median baseline at each missing rate. Four rates improved on both baselines;
the 90% condition remained worse than Median. Its negative gain is included.

## Frozen choices and refitting

The five settings were chosen with five-fold CV inside the 824 training rows.
Each final model and optimizer was initialized afresh, normalization and baseline
statistics were fitted again on observed cells of all Train rows, and training
used the rounded median of that setting's five selected epochs. No Test-based
early stopping or model changes were made.

| Missing rate | Selected GRAPE | Refit epochs | Node/edge dimension | Edge keep | Reconstruction loss |
|---|---|---:|---:|---:|---|
| 10% | V5_observed_long4800 | 4470 | 64/64 | 0.70 | MAE |
| 30% | V5_wide_long4000 | 3857 | 128/128 | 0.70 | MAE |
| 50% | V4_message3_decoder | 1300 | 64/64 | 0.70 | MAE |
| 70% | V2_smoothL1 | 362 | 64/64 | 0.70 | Smooth-L1, beta=0.03 |
| 90% | V5_sparse_keep90 | 131 | 64/64 | 0.90 | MAE |

All selected models use three EGraphSage layers, normalized embeddings, Adam with
learning rate 0.001, no weight decay or extra model dropout, and one training mask
per update. The 50% model uses upstream edge mode 3 and observed decoder context;
the others use mode 1. The 70% model uses original node inputs; the others augment
nodes with observed values and observation indicators. Training loss covers only
observed Train cells temporarily hidden by training edge dropout.

Recorded full-Train refits took 238.8, 354.6, 54.5, 8.2, and 1.8 seconds respectively
(about 10.97 minutes in total). These times exclude CV and earlier experiments.

## Independent Test results

| Missing rate | GRAPE RMSE | GRAPE MAE | Mean MAE | Median MAE | Reference | MAE gain | Rank |
|---|---:|---:|---:|---:|---|---:|---:|
| 10% | 0.090295 | 0.053856 | 0.177025 | 0.172186 | Median | +68.722343% | 1 |
| 30% | 0.175987 | 0.104576 | 0.186482 | 0.185078 | Median | +43.496272% | 1 |
| 50% | 0.219126 | 0.155286 | 0.192870 | 0.189242 | Median | +17.942872% | 1 |
| 70% | 0.242017 | 0.182813 | 0.190292 | 0.185947 | Median | +1.685685% | 1 |
| 90% | 0.280577 | 0.198631 | 0.200400 | 0.193411 | Median | -2.698950% | 2 |

![Independent Test RMSE and MAE](figures/final_test_metrics.jpg)

The 206 Test rows contain 175, 494, 823, 1157, and 1479 hidden cells at the five
assigned rates. All methods use the same fixed masks and normalization fitted
on all-Train observed cells. Errors are normalized, not physical-unit errors.
The table is rounded; the final score is the value recorded by the original
evaluation cell, computed before display rounding.

## Interpretation and limitations

- The largest gains occur at 10% and 30% missingness. As observed context becomes
  sparse, the benefit shrinks and turns negative against Median at 90%.
- At 90%, GRAPE still beats Mean in MAE, but Median is the required stronger
  reference. Choosing Mean instead or dropping this rate would change the score.
- GRAPE has the best RMSE at 10%, 30%, and 50%. At 70%, its RMSE of 0.242017 is
  worse than Mean's 0.23593; at 90%, 0.280577 is worse than both Mean's 0.25012
  and Median's 0.27975. MAE-based selection does not guarantee RMSE improvements.
- The selected CV gain was +26.855%, versus +25.8296% on Test, about 1.03
  percentage points lower. Recorded Test-minus-CV MAE differences are -0.007091,
  +0.004167, +0.013510, +0.008281, and +0.003449. CV uses fold-specific Train
  normalization, while Test uses all-Train normalization and different rows;
  these differences are descriptive, not an isolated causal generalization gap.
- Repeated CV selection can be optimistic. Fold sample SD is not a confidence
  interval. Test provides one split and one result per rate, not five repeated
  Test evaluations; the nested rate masks are also dependent.

The final notebook retains CV outputs from before a kernel restart and restored
setup/refit/Test outputs from after it. Execution counters therefore need not be
globally increasing. The restore script loaded saved choices without prediction.
This report was prepared from existing outputs; no training or evaluation was
rerun and no setting was adjusted after observing Test.
