"""스코프 없이 연습할 수 있는 가짜 파형을 만듭니다. 실제 측정 데이터가 아닙니다.

    python make_example.py                 # example.csv를 만든다
    python make_example.py my_test.csv     # 파일 이름을 직접 정함

Red와 IR을 번갈아 켠 센서 출력을 흉내 낸 것입니다. 아래의 값을 바꿔 가며 여러 경우를 만들 수 있습니다.
만들 때 넣은 AC와 DC를 알고 있으므로, 내 계산이 그 값을 되찾는지 확인하는 데 쓰세요.
잡음을 0으로 두고 먼저 맞춘 뒤, 잡음을 키워 가며 결과가 얼마나 흔들리는지 보는 것도 좋습니다.
"""
import sys

import numpy as np

# ---- 바꿔 볼 수 있는 값 ----
DURATION = 60.0        # 전체 길이 (s)
RATE = 1000            # 1초에 들어가는 점의 개수
OFF = 5.000            # LED를 모두 껐을 때의 센서 출력 (V)
SWITCH = 10.0          # LED 하나가 켜져 있는 시간 (s). IR부터 시작해 번갈아 켠다
DC = {"IR": 0.500, "Red": 0.400}      # LED가 켜지면 OFF에서 내려오는 크기 (V)
AC = {"IR": 0.0050, "Red": 0.0030}    # 맥동의 크기, 골에서 봉우리까지 (V)
PULSE = 75             # 맥박수 (BPM)
SETTLE = 0.2           # LED가 바뀐 뒤 전압이 자리 잡는 빠르기 (시정수, s)
NOISE = 0.001          # 잡음의 크기 (V, 표준편차)
DRIFT = 0.010          # 측정하는 동안 평균이 천천히 흘러가는 크기 (V)
STEP = 0.001           # 스코프가 구분하는 가장 작은 전압 (V). 0이면 계단 없음
SEED = 1               # 잡음의 모양을 정하는 번호. 바꾸면 다른 잡음이 나온다
# ---------------------------


def main():
    output = sys.argv[1] if len(sys.argv) > 1 else "example.csv"
    random = np.random.default_rng(SEED)
    time = -DURATION / 2 + np.arange(int(DURATION * RATE)) / RATE   # 스코프처럼 화면 가운데가 0초
    elapsed = time - time[0]

    # 한 박동의 모양: 기본 주파수에 두 배 주파수를 조금 더해 봉우리가 한쪽으로 기울게 한다.
    phase = 2 * np.pi * PULSE / 60 * elapsed
    beat = np.sin(phase) + 0.3 * np.sin(2 * phase + 1.0)
    beat = (beat - beat.min()) / (beat.max() - beat.min()) - 0.5    # 골에서 봉우리까지가 1

    names = ("IR", "Red")
    which = (elapsed // SWITCH).astype(int) % 2
    since = elapsed % SWITCH
    volts = np.empty(len(time))
    for index, name in enumerate(names):
        other = names[1 - index]
        on = which == index
        # 직전 LED의 수준에서 이 LED의 수준으로 넘어가는 중. 첫 구간은 이미 자리 잡은 것으로 본다.
        level = DC[name] + (DC[other] - DC[name]) * np.exp(-since[on] / SETTLE) * (elapsed[on] >= SWITCH)
        # 이 센서는 빛이 강할수록 출력이 내려간다.
        volts[on] = OFF - level - AC[name] * beat[on]
    volts += DRIFT * elapsed / DURATION + NOISE * random.standard_normal(len(time))
    if STEP > 0:
        volts = np.round(volts / STEP) * STEP

    with open(output, "w", newline="", encoding="utf-8") as file:
        file.write("in s,CH1 in V\r\n")
        for moment, value in zip(time, volts):
            file.write(f"{moment:.4E},{value:.4E}\r\n")

    ratio = (AC["Red"] / DC["Red"]) / (AC["IR"] / DC["IR"])
    print(f"저장: {output} (점 {len(time):,}개, {DURATION:g}초, 가짜 데이터)")
    print(f"LED를 끈 전압 {OFF:.3f} V. 실제 측정에서는 직접 재야 하는 값입니다.")
    for name in names:
        print(f"{name:>3}: DC {DC[name] * 1e3:.0f} mV, AC {AC[name] * 1e3:.1f} mV, AC/DC {AC[name] / DC[name] * 100:.3f} %")
    print(f"넣은 값으로 계산한 R = {ratio:.3f}, 맥박수 {PULSE} BPM")
    print("내 계산이 이 값을 되찾는지 확인해 보세요.")


if __name__ == "__main__":
    main()
