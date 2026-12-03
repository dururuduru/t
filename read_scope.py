"""스코프(R&S RTB2002 / RTB2004)의 CH1 파형을 USB로 읽어 CSV 파일로 저장합니다.

    python read_scope.py                  # 지금 화면의 파형을 읽어 waveform_날짜_시각.csv로 저장
    python read_scope.py red_only.csv     # 파일 이름을 직접 정함

먼저 스코프 화면을 원하는 모습으로 맞추고 [Run Stop]으로 멈춘 뒤 실행하세요.
이 스크립트는 화면에 있는 파형을 그대로 가져올 뿐, 스코프의 설정은 바꾸지 않습니다.
"""
import argparse
import csv
import sys
import warnings
from datetime import datetime

import pyvisa

# pyvisa-py가 네트워크 장비 검색에 쓰는 패키지가 없다고 알리는 경고. USB만 쓰므로 숨깁니다.
warnings.filterwarnings("ignore", module="pyvisa_py")

CHECKLIST = """스코프를 찾지 못했습니다. 다음을 차례로 확인하세요.
  1. USB 케이블이 스코프 뒷면의 네모난 Type-B 포트에 꽂혀 있는가
  2. 충전 전용이 아니라 데이터 전송이 되는 케이블인가
  3. 스코프의 Menu > Setup > Interface > USB > Parameter 가 USB TMC 인가
  4. Windows: NI-VISA 또는 R&S VISA 를 설치하고 케이블을 다시 꽂았는가
     macOS: brew install libusb 를 실행했는가"""


def mac_libusb():
    """macOS에서 Homebrew로 설치한 libusb를 파이썬이 찾지 못할 때 위치를 알려 줍니다."""
    try:
        import os
        import usb.backend.libusb1 as backend
    except ImportError:
        return
    if backend.get_backend() is None:
        for path in ("/opt/homebrew/lib/libusb-1.0.dylib", "/usr/local/lib/libusb-1.0.dylib"):
            if os.path.exists(path) and backend.get_backend(find_library=lambda _: path):
                return


def connect(backend, address):
    manager = pyvisa.ResourceManager(backend)
    addresses = [address] if address else [a for a in manager.list_resources() if a.upper().startswith("USB")]
    for candidate in addresses:
        try:
            scope = manager.open_resource(candidate)
            scope.timeout = 30000            # 응답 대기 시간 (ms). 긴 파형은 몇 초가 걸립니다
            scope.write_termination = "\n"
            scope.read_termination = "\n"
            name = scope.query("*IDN?").strip()
        except Exception as error:           # 다른 USB 장비이거나 응답이 없는 경우
            print(f"  {candidate}: 응답 없음 ({error})")
            continue
        if address or "RTB" in name.upper():
            print(f"연결: {name}")
            return scope
        scope.close()
    sys.exit(CHECKLIST)


def read(scope, channel):
    """(시작 시각, 끝 시각, 전압 목록)을 돌려줍니다."""
    scope.write("FORM ASC")                  # 값을 글자로 받는다
    for _ in range(2):
        # 응답: 시작 시각(s), 끝 시각(s), 점의 개수, 한 구간의 값 개수
        header = scope.query(f"CHAN{channel}:DATA:HEAD?").strip()
        start, end, count, per_interval = header.split(",")
        volts = scope.query_ascii_values(f"CHAN{channel}:DATA?")
        if len(volts) == int(count) * int(per_interval):
            return float(start), float(end), int(per_interval), volts
        # 스코프가 계속 측정 중이면 그 사이에 파형이 바뀔 수 있어 한 번 더 읽습니다.
    sys.exit("머리말의 점 개수와 받은 값의 개수가 다릅니다. [Run Stop]으로 멈춘 뒤 다시 실행하세요.")


def main():
    parser = argparse.ArgumentParser(description="스코프 CH1 파형을 CSV로 저장")
    parser.add_argument("output", nargs="?", default=datetime.now().strftime("waveform_%Y%m%d_%H%M%S.csv"),
                        help="저장할 CSV 파일 이름")
    parser.add_argument("--channel", type=int, default=1, choices=(1, 2, 3, 4), help="읽을 채널 (기본 1)")
    parser.add_argument("--address", help="VISA 주소를 직접 지정. 예: USB0::0x0AAD::...::INSTR")
    parser.add_argument("--backend", default="@py" if sys.platform == "darwin" else "",
                        help="VISA 종류. macOS 기본은 @py (pyvisa-py), Windows 기본은 설치된 VISA")
    options = parser.parse_args()

    if sys.platform == "darwin":
        mac_libusb()
    scope = connect(options.backend, options.address)
    start, end, per_interval, volts = read(scope, options.channel)
    scope.close()

    # 전압 값에는 시간이 들어 있지 않습니다. 시작과 끝 시각 사이를 같은 간격으로 나눠 시간축을 만듭니다.
    count = len(volts) // per_interval
    step = (end - start) / (count - 1)
    with open(options.output, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["in s", f"CH{options.channel} in V"])   # 스코프가 USB 메모리에 저장하는 CSV와 같은 모양
        for index, value in enumerate(volts):
            writer.writerow([f"{start + (index // per_interval) * step:.6E}", f"{value:.6E}"])

    print(f"점 {count:,}개, {start:.3f} s ~ {end:.3f} s, 간격 {step * 1e3:.4g} ms")
    print(f"전압 최소 {min(volts):.4f} V, 최대 {max(volts):.4f} V")
    print(f"저장: {options.output}")


if __name__ == "__main__":
    main()
