### 4.2 CV Results of the Final Settings (Validation only)

The table and learning curves below use only the five validation folds inside Train.
They show the five selected epochs, their rounded-median refit length E*, MAE at each
fold's selected checkpoint, and MAE at the common E*. Baselines use observed cells
of the four training folds. CV gains compare fold-mean MAEs with the better baseline.

MAE at E* matches the chosen duration rather than each fold's individual minimum.
E* is still selected using the same validation folds, so this is not an independent
or unbiased generalization estimate. No independent Test targets are accessed here.

**4.2 최종 설정의 CV 결과.** checkpoint와 같은 재학습 길이 $E^*$에서의 MAE를
구분한다. $E^*$ 자체도 같은 CV로 선택했으므로 독립 검증값은 아니다. 곡선 음영은
fold 범위이며 신뢰구간이 아니다. 네 브랜치 비교와 최종 CV의 RMSE·MAE 분석은
Results Report §3–§4에 정리했다.
