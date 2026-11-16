"""Restore saved v5 choices after a kernel restart. No fitting or prediction.

1. In AILAB_w9_v5.ipynb, select the '# 4.3 -- CV only' code cell and use
   Run > Run All Above Selected Cell (do not execute the selected CV loop).
2. Upload this file alongside that notebook, add a code cell above section 5,
   and run: %run -i AILAB_w9_v5_restore_session.py
3. Follow the printed next step. The original Test cell is never modified.
"""
import copy
import json
from pathlib import Path

_required = ["MISSING_RATES", "pd", "np", "torch", "display", "OriginalGRAPE",
             "make_partition_data", "fit_full_train", "all_train_rows",
             "independent_test_rows", "missing_masks", "DATA_SHA256",
             "SOURCE_COMMIT", "protocol_fingerprint", "implementation_fingerprint"]
_missing = [name for name in _required if name not in globals()]
if _missing:
    raise RuntimeError(
        "먼저 v5 노트북에서 '# 4.3' CV 코드 셀을 선택하고 "
        "Run > Run All Above Selected Cell을 실행하세요. "
        "CV 학습 셀 자체는 실행할 필요 없습니다. 누락: " + ", ".join(_missing))

if globals().get("IMPLEMENTATION_REVISION") != "w9_v5.0":
    raise ValueError("이 복구 코드는 AILAB_w9_v5.ipynb 전용입니다. v5 탭에서 실행하세요.")

_candidates = [Path(globals().get("OUTPUT_ROOT", "results/grape_w9_v5"))]
for _base in [Path.cwd(), *list(Path.cwd().parents)[:3]]:
    _candidates.extend([_base / "results/grape_w9_v5", _base / "grape_w9_v5"])
_found = []
for _folder in _candidates:
    if (_folder / "selected_configurations.json").is_file():
        _resolved = _folder.resolve()
        if _resolved not in _found:
            _found.append(_resolved)
if not _found:
    raise FileNotFoundError(
        "저장된 selected_configurations.json을 찾지 못했습니다. "
        "Jupyter 왼쪽 파일 목록에서 results/grape_w9_v5 폴더를 확인하세요. "
        f"현재 작업 폴더: {Path.cwd()}")

OUTPUT_ROOT = _found[0]
CV_CHECKPOINT_ROOT = OUTPUT_ROOT / "cv_checkpoints"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
_mandatory = ["selected_configurations.json", "selected_settings.csv",
              "cv_summary.csv", "cv_selected_training_runs.csv"]
_absent = [str(OUTPUT_ROOT / name) for name in _mandatory if not (OUTPUT_ROOT / name).is_file()]
if _absent:
    raise FileNotFoundError("다음 CV 저장 파일이 필요합니다:\n" + "\n".join(_absent))

_manifest_path = OUTPUT_ROOT / "run_manifest.json"
if _manifest_path.is_file():
    _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
    if _manifest["revision"] != "w9_v5.0" or _manifest["protocol"] != protocol_fingerprint:
        raise ValueError("저장된 CV의 버전 또는 고정 분할/마스크가 현재 v5 설정과 다릅니다.")
    if _manifest["source_commit"] != SOURCE_COMMIT:
        raise ValueError("저장된 CV의 원본 GRAPE source commit이 다릅니다.")

_choices = json.loads((OUTPUT_ROOT / "selected_configurations.json").read_text(encoding="utf-8"))
final_configs, selected_epochs, selected_experiments = {}, {}, {}
for _rate in MISSING_RATES:
    _saved = _choices[f"{_rate:.2f}"]
    final_configs[_rate] = copy.deepcopy(_saved["config"])
    selected_epochs[_rate] = int(_saved["selected_epochs"])
    selected_experiments[_rate] = final_configs[_rate]["experiment"]
    if selected_epochs[_rate] < 1 or final_configs[_rate]["missing_rate"] != _rate:
        raise ValueError(f"저장된 선택 설정의 결측률/epoch가 올바르지 않습니다: {_rate}")

selection_table = pd.read_csv(OUTPUT_ROOT / "selected_settings.csv")
selected_summary = selection_table.rename(columns={"Selected experiment": "Model"}).copy()
cv_summary = pd.read_csv(OUTPUT_ROOT / "cv_summary.csv")
training_results = pd.read_csv(OUTPUT_ROOT / "cv_selected_training_runs.csv")
if len(selection_table) != 5 or len(cv_summary) != 15 or len(training_results) != 25:
    raise ValueError("CV 저장 표가 완전하지 않습니다. 선택 5개, CV 요약 15개, 선택 fold 25개가 필요합니다.")
for _rate in MISSING_RATES:
    _runs = training_results.loc[training_results["Missing rate"] == _rate]
    if len(_runs) != 5 or set(_runs["Fold"].astype(int)) != {1, 2, 3, 4, 5}:
        raise ValueError(f"5-fold 기록이 완전하지 않습니다: {_rate}")
    _median_epoch = max(1, int(np.floor(_runs["Selected epoch"].median() + 0.5)))
    if _median_epoch != selected_epochs[_rate] or set(_runs["Experiment"]) != {selected_experiments[_rate]}:
        raise ValueError(f"저장된 fold 기록과 최종 선택 JSON이 일치하지 않습니다: {_rate}")
_fold_path = OUTPUT_ROOT / "cv_selected_fold_results.csv"
if _fold_path.is_file():
    cv_results = pd.read_csv(_fold_path)
_report_path = OUTPUT_ROOT / "cv_results_report.md"
if _report_path.is_file():
    cv_report_text = _report_path.read_text(encoding="utf-8")
else:
    cv_report_text = "### Restored CV selection\n\n" + selection_table.to_string(index=False)

print("CV 선택 정보 복구 완료:", OUTPUT_ROOT)
display(selection_table.round(6))

# Read checkpoint metadata only: no model construction, forward, or Test target access.
trained_checkpoints = []
_checkpoint_paths = [OUTPUT_ROOT / f"grape_missing{int(rate*100):02d}_full_train.pt" for rate in MISSING_RATES]
for _rate, _checkpoint in zip(MISSING_RATES, _checkpoint_paths):
    if not _checkpoint.is_file():
        continue
    _state = torch.load(_checkpoint, map_location="cpu", weights_only=True)
    if (_state["config"] != final_configs[_rate]
            or int(_state["selected_epoch"]) != selected_epochs[_rate]
            or _state["source_commit"] != SOURCE_COMMIT
            or _state["data_sha256"] != DATA_SHA256
            or _state.get("protocol_fingerprint") != protocol_fingerprint
            or not np.array_equal(_state["training_rows"].numpy(), all_train_rows)
            or not np.array_equal(_state["test_rows"].numpy(), independent_test_rows)
            or not torch.equal(_state["missing_mask"], torch.tensor(missing_masks[_rate]))):
        raise ValueError(f"전체 Train checkpoint가 저장된 v5 선택/프로토콜과 다릅니다: {_checkpoint}")
    trained_checkpoints.append(_checkpoint)
    del _state

FINAL_MODELS_READY = len(trained_checkpoints) == 5
_test_path = OUTPUT_ROOT / "independent_test_results.csv"
if _test_path.is_file():
    # Restore the flag already used by the original evaluation cell after a completed Test.
    test_results = pd.read_csv(_test_path)
    if len(test_results) != 15 or test_results.duplicated(["Missing rate", "Model"]).any():
        raise ValueError("저장된 Test 결과 표가 완전하지 않습니다. Test를 다시 실행하지 말고 파일을 확인하세요.")
    _mae = test_results.pivot(index="Missing rate", columns="Model", values="MAE").sort_index()
    if list(_mae.index) != MISSING_RATES or not np.isfinite(_mae.to_numpy()).all():
        raise ValueError("저장된 Test 표의 결측률 또는 수치가 올바르지 않습니다.")
    _baselines = _mae[["Mean baseline", "Median baseline"]]
    _reference = _baselines.min(axis=1)
    if (_reference <= 0).any():
        raise ValueError("Baseline MAE가 0 이하여서 상대 개선율을 계산할 수 없습니다.")
    gain_results = pd.DataFrame({
        "Missing rate (%)": _mae.index * 100,
        "GRAPE Test MAE": _mae["GRAPE"].to_numpy(),
        "Mean baseline MAE": _mae["Mean baseline"].to_numpy(),
        "Median baseline MAE": _mae["Median baseline"].to_numpy(),
        "Runner-up / best competitor": _baselines.idxmin(axis=1).to_numpy(),
        "Reference Test MAE": _reference.to_numpy(),
        "GRAPE rank": _mae.rank(axis=1, method="min")["GRAPE"].to_numpy().astype(int),
        "MAE gain (%)": (100 * (_reference - _mae["GRAPE"]) / _reference).to_numpy()})
    average_gain = float(gain_results["MAE gain (%)"].sum()) / 5
    _final_independent_test_evaluated = True
    print("기존 Test 결과를 복구했습니다. Test를 재평가하지 말고 7번의 보고 코드 셀을 실행하세요.")
    display(test_results.round(6))
    display(gain_results.round(6))
    print(f"저장된 Test 표의 평균 개선율: {average_gain:+.4f}%")
elif FINAL_MODELS_READY:
    print("전체 Train 모델 5개를 모두 확인했습니다. 5번 재학습은 건너뛰고 6번 원본 Test 셀을 실행하세요.")
else:
    print(f"전체 Train 모델 파일: {len(trained_checkpoints)}/5개.")
    print("다음 단계: 5번 전체 Train 재학습 셀을 실행하세요. 완료 후 6번 Test 셀을 한 번 실행합니다.")
    if trained_checkpoints:
        print("5번 셀은 고정된 설정으로 5개 모델을 새로 학습해 기존 파일을 교체합니다.")
print("이 복구 스크립트는 학습·추론·Test 평가를 수행하지 않았습니다.")
