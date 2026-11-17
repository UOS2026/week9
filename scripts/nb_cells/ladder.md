### 4.3 Improvement Ladder (Validation only)

The sweep scripts reuse the notebook's fixed split, folds, missing masks,
normalization and evaluation functions; only configurable model arguments and
training strategies are extended. Stages compare changes on top of the previous
configuration. Joint changes, such as L1 with dropped-cell supervision and PReLU
with edge mode 3, are identified in the Results Report rather than treated as
isolated single-variable effects.

A full five-rate variant uses three training seed offsets (42, 1042, 2042),
five folds and five rates: 75 fits. The 73 variant records include partial-rate
sweeps: 67 full-rate records plus six partial-rate records, totaling 5,205 CV fits.
The primary ladder score averages five-rate CV gains at each seed's rounded-median
refit duration E*. The independent Test is not used by the ladder.

Two final candidates, edge keep 0.6 and 0.5, were checked using five fresh training
seed offsets (3042 through 7042), totaling another 250 fits. Their mean gains at E*
were 33.5153% and 33.4343%. The small ordering difference reversed from the ladder
seeds, so the existing keep 0.6 setting was retained. These runs keep the same row
folds and missing masks: they assess training randomness, not independent data
generalization or complete removal of model-selection bias.

**4.3 단계별 개선 과정.** 아래 표·그림은 저장된 Train 내부 CV 기록이다. 변형
기록 수와 실제 fit 수를 구분하며, 특정 결측률만 시험한 변형도 있다. 작은 차이는
새 학습 seed에서 다시 확인했다. 실험별 채택·탈락 근거와 정확한 횟수는 Results
Report §3.4–§4.3에, 다른 세 브랜치의 실험은 §3.1–§3.3에 정리했다.
