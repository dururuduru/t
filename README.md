# PPG Red/IR Oximetry 프로젝트: 코드와 데이터

2026-2 바이오전기전자실험 PPG 프로젝트 결과레포트의 신호처리 코드와 측정 데이터입니다.
KY-039 센서 하나와 Red·IR LED를 10초씩 번갈아 켜 측정한 파형에서 AC, DC, R, SpO2, 맥박수를 구합니다.

## 결과 요약

| 항목 | 값 |
| --- | --- |
| R (같은 조건 3주기) | 1.12–1.45 (평균 1.32, 표준편차 0.18) |
| 교육용 SpO2 | 72.0–81.8 % (평균 76.0 %) |
| 맥박수 | 63–72 BPM |

SpO2 = −3.3R² − 21.1R + 109.6 (교육용 경험식, R 0.4–3.4에서만 사용)

## 실행

```bash
pip install -r requirements.txt
python ppg_analysis.py
```

한 번 실행하면 `results/`의 표와 요약, `figures/`의 그림 1–5가 다시 만들어집니다.

```bash
python ppg_analysis.py --signal data/red_ir_1.csv --tag red_ir_1 --no-figures   # 실패한 첫 시도 분석
python ppg_dashboard.py data/red_only.csv --off-file data/off.csv --first red --origin -23.145   # 대시보드로 교차 확인
```

## 파일

| 파일 | 내용 |
| --- | --- |
| `ppg_analysis.py` | 레포트의 분석 전체: 전환 시각 검출, 구간 나누기, DC·AC·맥박수, R·SpO2, 비교 계산과 그림 |
| `ppg_dashboard.py`, `ppg_dashboard_peaks.py` | 측정 중 결과를 한 화면에 보던 대시보드 (사인파 맞춤 AC) |
| `waveform.py`, `filter_example.py`, `plot_waveform.py`, `read_scope.py`, `make_example.py` | 조교 제공 코드 |
| `data/red_only.csv` | 결과에 쓴 측정. 60 s, Red/IR 10 s 교대 (파일 이름과 달리 두 LED가 번갈아 켜진 기록) |
| `data/off.csv` | LED를 모두 끈 기준 (V_off = 4.9237 V) |
| `data/red_ir_1.csv` | 첫 시도. 한쪽 LED 빛이 센서에 거의 닿지 않아 결과에서 제외 |
| `data/test.csv` | 스코프 AC 결합으로 잰 시험 파형 |
| `results/` | 구간별(`*_windows.csv`), 주기별(`*_cycles.csv`), 이웃 짝(`*_pairs.csv`) 표와 요약(`*_summary.txt`) |
| `figures/` | 그림 1 원본 파형, 2 필터 후 맥박, 3 R과 경험식, 4 회로 필터 vs PC 필터, 5 실패한 시도 |

## 처리 방법

1. `off.csv` 평균 = V_off.
2. 5 Hz 저역통과 후 기울기 최대점으로 LED 전환 시각을 찾는다 (간격 10.000 s).
3. 평균 전압이 낮은 구간(빛이 많음) = IR, 높은 구간 = Red. 전환 직후 1.0 s, 직전 0.3 s는 버린다.
4. DC = V_off − 구간 평균. AC = 0.5–8 Hz 2차 Butterworth(양방향) 후 박동별 '봉우리 − 앞 골'의 중앙값. 맥박수 = 60 / 봉우리 간격 중앙값.
5. IR 구간 + 바로 뒤 Red 구간 = 한 주기. R = (AC_Red/DC_Red) / (AC_IR/DC_IR).
