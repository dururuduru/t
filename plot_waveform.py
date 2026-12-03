"""CSV로 저장한 파형을 그림으로 봅니다.

    python plot_waveform.py my_file.csv                       # 전체
    python plot_waveform.py my_file.csv --start 12 --end 18   # 12초부터 18초까지만 확대
    python plot_waveform.py my_file.csv --save raw.png        # 창을 띄우지 않고 그림 파일로 저장
"""
import argparse

import matplotlib.pyplot as plt

from waveform import cut, describe, load


def main():
    parser = argparse.ArgumentParser(description="파형 CSV 그리기")
    parser.add_argument("file", help="CSV 파일")
    parser.add_argument("--start", type=float, help="그릴 범위의 시작 (s)")
    parser.add_argument("--end", type=float, help="그릴 범위의 끝 (s)")
    parser.add_argument("--save", help="그림을 저장할 파일 이름 (.png)")
    options = parser.parse_args()

    time, volts = cut(*load(options.file), options.start, options.end)
    print(describe(time, volts))

    figure, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
    axis.plot(time, volts, linewidth=0.8)
    axis.set(xlabel="Time (s)", ylabel="CH1 voltage (V)", title=options.file)
    axis.grid(alpha=0.3)
    if options.save:
        figure.savefig(options.save, dpi=150)
        print(f"저장: {options.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
