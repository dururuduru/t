"""CSV 파일에서 시간과 전압을 읽는 함수. 다른 스크립트가 불러다 씁니다.

    from waveform import load
    time, volts = load("my_file.csv")

스코프가 USB 메모리에 저장한 CSV와 read_scope.py가 만든 CSV를 모두 읽습니다.
두 파일 모두 첫 줄이 제목이고, 그 아래로 "시간(s),전압(V)"이 한 줄에 하나씩 있습니다.
"""
import numpy as np


def load(path):
    """(시간 배열, 전압 배열)을 돌려줍니다. 단위는 초와 볼트입니다."""
    time, volts = [], []
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            fields = line.strip().split(",")
            try:
                moment, value = float(fields[0]), float(fields[1])
            except (ValueError, IndexError):
                continue  # 제목 줄, 빈 줄, 설명 줄
            time.append(moment)
            volts.append(value)
    if len(time) < 2:
        raise ValueError(f"{path}: 숫자로 된 '시간,전압' 줄을 찾지 못했습니다.")
    time, volts = np.array(time), np.array(volts)

    # 스코프의 수집 모드에 따라 한 시각에 값이 두 개씩(쌍으로) 저장되기도 합니다.
    # 이때는 시각이 두 번씩 반복되므로, 두 값의 평균을 그 시각의 전압으로 씁니다.
    if time[0] == time[1]:
        count = len(time) // 2 * 2
        time = time[:count:2]
        volts = volts[:count].reshape(-1, 2).mean(axis=1)
        print("알림: 한 시각에 값이 두 개씩 있는 파일입니다. 두 값의 평균을 사용합니다.")
    return time, volts


def describe(time, volts):
    """파형의 기본 정보를 글자로 돌려줍니다."""
    step = (time[-1] - time[0]) / (len(time) - 1)
    return (f"점 {len(time):,}개, {time[0]:.3f} s ~ {time[-1]:.3f} s, "
            f"간격 {step * 1e3:.4g} ms (초당 {1 / step:,.0f}개)\n"
            f"전압 최소 {volts.min():.4f} V, 최대 {volts.max():.4f} V, 평균 {volts.mean():.4f} V")


def cut(time, volts, start=None, end=None):
    """start초부터 end초까지만 남깁니다. None이면 그쪽 끝은 자르지 않습니다."""
    keep = np.ones(len(time), dtype=bool)
    if start is not None:
        keep &= time >= start
    if end is not None:
        keep &= time <= end
    if keep.sum() < 2:
        raise ValueError("고른 시간 범위에 데이터가 없습니다.")
    return time[keep], volts[keep]
