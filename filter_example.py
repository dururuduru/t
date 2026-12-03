"""디지털 대역통과 필터의 사용 예. 걸러내기 전과 후의 파형, 그리고 주파수 성분을 나란히 그립니다.

    python filter_example.py my_file.csv --low 낮은쪽Hz --high 높은쪽Hz
    python filter_example.py my_file.csv --low ... --high ... --start 12 --end 18

--low 와 --high 는 남길 주파수 범위의 양 끝입니다. 값은 직접 정하세요.
맥박이 1초에 몇 번 뛰는지(Hz), 없애고 싶은 것은 몇 Hz인지에서 시작하면 됩니다.
지금까지 회로로 만들던 고역통과, 저역통과 필터를 계산으로 대신하는 것입니다.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from waveform import cut, describe, load


def bandpass(volts, rate, low, high, order=2):
    """low ~ high Hz만 남깁니다. rate는 1초에 들어 있는 점의 개수입니다.

    Butterworth 필터를 앞에서 뒤로, 다시 뒤에서 앞으로 두 번 적용합니다(sosfiltfilt).
    회로 필터와 달리 시간 지연이 생기지 않는 대신, 측정이 끝난 데이터에만 쓸 수 있습니다.
    """
    sections = butter(order, [low, high], btype="bandpass", fs=rate, output="sos")
    return sosfiltfilt(sections, volts)


def spectrum(volts, rate):
    """(주파수 배열, 각 주파수 성분의 진폭)을 돌려줍니다. 진폭의 단위는 입력과 같습니다."""
    window = np.hanning(len(volts))
    amplitude = np.abs(np.fft.rfft((volts - volts.mean()) * window)) * 2 / window.sum()
    return np.fft.rfftfreq(len(volts), 1 / rate), amplitude


def main():
    parser = argparse.ArgumentParser(description="디지털 대역통과 필터 예")
    parser.add_argument("file", help="CSV 파일")
    parser.add_argument("--low", type=float, required=True, help="남길 범위의 낮은 쪽 주파수 (Hz)")
    parser.add_argument("--high", type=float, required=True, help="남길 범위의 높은 쪽 주파수 (Hz)")
    parser.add_argument("--start", type=float, help="사용할 범위의 시작 (s)")
    parser.add_argument("--end", type=float, help="사용할 범위의 끝 (s)")
    parser.add_argument("--save", help="그림을 저장할 파일 이름 (.png)")
    options = parser.parse_args()

    time, volts = cut(*load(options.file), options.start, options.end)
    print(describe(time, volts))
    rate = (len(time) - 1) / (time[-1] - time[0])
    if not 0 < options.low < options.high < rate / 2:
        parser.error(f"0 < low < high < {rate / 2:.0f} Hz (초당 점 개수의 절반) 이어야 합니다.")

    filtered = bandpass(volts, rate, options.low, options.high)

    figure, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 9), layout="constrained")
    top.plot(time, volts, linewidth=0.8)
    top.set(xlabel="Time (s)", ylabel="Voltage (V)", title="Before filtering")
    middle.plot(time, filtered * 1e3, linewidth=0.8, color="tab:red")
    middle.set(xlabel="Time (s)", ylabel="Voltage (mV)",
               title=f"After {options.low:g}-{options.high:g} Hz band-pass")
    for label, trace, color in (("before", volts, "tab:blue"), ("after", filtered, "tab:red")):
        frequency, amplitude = spectrum(trace, rate)
        shown = (frequency > 0) & (frequency <= 100)
        bottom.semilogy(frequency[shown], amplitude[shown] * 1e3, linewidth=0.8, color=color, label=label)
    bottom.set(xlabel="Frequency (Hz)", ylabel="Amplitude (mV)", title="Frequency content")
    bottom.legend()
    for axis in (top, middle, bottom):
        axis.grid(alpha=0.3)

    if options.save:
        figure.savefig(options.save, dpi=150)
        print(f"저장: {options.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
