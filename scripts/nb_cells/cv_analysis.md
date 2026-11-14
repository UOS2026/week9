### 4.2 CV Results of the Final Settings (Validation only)

The table below uses only the five Train-internal validation folds from the run above; the independent Test rows are not accessed. For each missing rate it lists the five CV-selected epochs, the refit length $E^*$ (rounded median), GRAPE's Validation MAE at each fold's selected checkpoint (the supplied CV metric), GRAPE's Validation MAE **at $E^*$** (what the full-Train refit actually trains to, so a less optimistic estimate), and the Mean/Median baselines fitted on the four training folds. The CV gain uses the same formula as the final score, $100(B_r-G_r)/B_r$ with $B_r=\min(\text{Mean},\text{Median})$ on fold-averaged MAE.

**4.2 최종 설정의 CV 결과 (Validation만 사용).** 위 실행의 Train 내부 5개 Validation fold만 사용했고 독립 Test는 보지 않았다. "MAE at E*"는 최종 재학습 길이에서의 Validation MAE라서, fold마다 가장 좋은 checkpoint를 고른 값보다 덜 낙관적이다.
