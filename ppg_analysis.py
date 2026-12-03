"""Red/IR 번갈아 켜기 PPG 파형에서 AC, DC, R, SpO2, 맥박수를 구하는 분석 스크립트.

레포트의 표와 그림은 모두 이 스크립트 한 번 실행으로 다시 만들어진다.

    python ppg_analysis.py                                   # 기본: data/red_only.csv + data/off.csv
    python ppg_analysis.py --signal data/red_ir_1.csv --tag red_ir_1 --no-figures

처리 순서
 1. off.csv(LED를 모두 끈 상태)의 평균 = V_off. 1초 평균의 최소~최대를 V_off의 불확도로 본다.
 2. 신호 파일에서 LED가 바뀌는 순간(계단)을 자동으로 찾는다(5 Hz 저역통과 후 기울기 최대점).
 3. 계단 사이의 각 구간을 LED 하나의 구간으로 본다. 평균 전압이 낮은 쪽(빛이 많은 쪽)을 IR,
    높은 쪽을 Red로 이름 붙인다(--swap 으로 반대로 바꿀 수 있다).
 4. 구간마다 전환 직후 1.0 s, 다음 전환 직전 0.3 s를 버리고(안정 구간),
    DC = V_off - 구간 평균,  AC = 0.5-8 Hz 대역통과(2차 Butterworth, 양방향) 후
    박동마다 '봉우리 - 바로 앞 골'의 중앙값.
 5. IR 구간과 바로 뒤의 Red 구간을 한 주기로 묶어 R = (AC_Red/DC_Red)/(AC_IR/DC_IR),
    SpO2 = -3.3 R^2 - 21.1 R + 109.6 (교육용 경험식, R 0.4-3.4에서만 사용).
 6. 비교 계산: AC 구하는 방법 4가지, 필터 대역, 안정 구간 길이, V_off를 빼지 않은 경우,
    V_off 불확도, 회로(인과) 필터와 PC(양방향) 필터의 차이.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, lfilter, sosfiltfilt

from waveform import load

HERE = Path(__file__).resolve().parent
LOW, HIGH = 0.5, 8.0          # 디지털 대역통과 범위 (Hz)
TRIM_HEAD, TRIM_TAIL = 1.0, 0.3   # 전환 직후/직전에 버리는 시간 (s)
EDGE_GUARD = 0.5              # 필터 양 끝의 출렁임을 피하려고 추정에서 빼는 시간 (s)


# ---------------------------------------------------------------- 기본 계산
def rate_of(t):
    return (len(t) - 1) / (t[-1] - t[0])


def bandpass(x, fs, low=LOW, high=HIGH, order=2):
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def spo2_of(r):
    """교육용 경험식. R이 0.4-3.4 밖이면 nan."""
    r = np.asarray(r, dtype=float)
    out = -3.3 * r ** 2 - 21.1 * r + 109.6
    return np.where((r >= 0.4) & (r <= 3.4), out, np.nan)


def find_edges(t, v, fs):
    """LED 전환 시각(s) 목록. 5 Hz 저역통과 후 기울기가 큰 점들을 묶어 각 묶음의 최대점."""
    smooth = sosfiltfilt(butter(2, 5, fs=fs, output="sos"), v)
    slope = np.abs(np.diff(smooth)) * fs
    idx = np.flatnonzero(slope > 0.3 * slope.max())
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 0.5 * fs) + 1)
    return [float(t[g[np.argmax(slope[g])]]) for g in groups if len(g)]


def beats(y, fs, bpm_guess=None):
    """대역통과된 파형에서 봉우리와 골의 인덱스."""
    spread = np.percentile(y, 97.5) - np.percentile(y, 2.5)
    distance = int(0.4 * fs)          # 150 BPM보다 빠른 박동은 없다고 본다
    peaks, _ = find_peaks(y, distance=distance, prominence=0.3 * spread)
    troughs, _ = find_peaks(-y, distance=distance, prominence=0.3 * spread)
    return peaks, troughs


def fundamental_pp(x, y, f0):
    """맥박 기본 주파수 f0 근처에서 사인파를 맞춘 뒤 그 골-봉우리 크기(2 x 진폭)."""
    best = None
    for f in np.linspace(0.9 * f0, 1.1 * f0, 201):
        w = 2 * np.pi * f * x
        m = np.column_stack((np.sin(w), np.cos(w), np.ones_like(w)))
        coef, *_ = np.linalg.lstsq(m, y, rcond=None)
        err = np.mean((y - m @ coef) ** 2)
        if best is None or err < best[0]:
            best = (err, f, 2 * np.hypot(coef[0], coef[1]))
    return best[2], best[1]


def window_stats(t, v, fs, a, b, v_off, low=LOW, high=HIGH, head=TRIM_HEAD, tail=TRIM_TAIL):
    """LED 한 구간의 DC, AC(여러 방법), 맥박수."""
    start = a + head if a > t[0] + 1e-6 else a
    end = b - tail if b < t[-1] - 1e-6 else b
    keep = (t >= start) & (t < end)
    tt, vv = t[keep], v[keep]
    res = dict(start=a, end=b, used_start=float(tt[0]), used_end=float(tt[-1]),
               used_s=float(tt[-1] - tt[0]), on_mean=float(vv.mean()), dc=float(v_off - vv.mean()))
    if res["used_s"] < 3.0:
        res["usable"] = False
        return res
    y_full = bandpass(vv - vv.mean(), fs, low, high)
    guard = (tt >= tt[0] + EDGE_GUARD) & (tt <= tt[-1] - EDGE_GUARD)
    y, ty = y_full[guard], tt[guard]
    pk, tr = beats(y, fs)
    amps = [y[p] - y[tr[tr < p][-1]] for p in pk if np.any(tr < p)]
    ibi = np.diff(ty[pk])
    bpm = 60 / np.median(ibi) if len(ibi) else np.nan
    raw = vv[(tt >= tt[0] + EDGE_GUARD) & (tt <= tt[-1] - EDGE_GUARD)]
    ac_fund, f_fit = fundamental_pp(ty - ty[0], y, bpm / 60 if np.isfinite(bpm) else 1.2)
    res.update(usable=True, t=tt, raw=vv, y=y_full, guard=guard, peaks=pk, troughs=tr,
               n_beats=len(amps), bpm=float(bpm), bpm_fit=float(60 * f_fit),
               ibi_sd_ms=float(np.std(ibi) * 1e3) if len(ibi) > 1 else np.nan,
               ac_beat=float(np.median(amps)) if amps else np.nan,
               ac_beat_min=float(np.min(amps)) if amps else np.nan,
               ac_beat_max=float(np.max(amps)) if amps else np.nan,
               ac_fund=float(ac_fund),
               ac_filt_maxmin=float(np.ptp(y)),
               ac_raw_maxmin=float(np.ptp(raw - raw.mean())))
    return res


def analyze(signal, off, swap=False, low=LOW, high=HIGH, head=TRIM_HEAD, tail=TRIM_TAIL, v_off=None):
    t_off, v_offs = load(off)
    fs_off = rate_of(t_off)
    n = int(round(fs_off))
    sec_means = v_offs[: len(v_offs) // n * n].reshape(-1, n).mean(axis=1)
    off_info = dict(mean=float(v_offs.mean()), sec_min=float(sec_means.min()),
                    sec_max=float(sec_means.max()), std=float(v_offs.std()))
    if v_off is None:
        v_off = off_info["mean"]

    t, v = load(signal)
    fs = rate_of(t)
    edges = find_edges(t, v, fs)
    bounds = [float(t[0])] + edges + [float(t[-1])]
    wins = [window_stats(t, v, fs, a, b, v_off, low, high, head, tail) for a, b in zip(bounds[:-1], bounds[1:])]

    # 평균 전압으로 두 무리로 나눈다: 낮은 쪽 = 빛이 많다 = IR
    levels = np.array([w["on_mean"] for w in wins])
    split = (levels.min() + levels.max()) / 2
    for w in wins:
        low_level = w["on_mean"] < split
        w["led"] = ("Red" if low_level else "IR") if swap else ("IR" if low_level else "Red")
    for i, w in enumerate(wins, 1):
        w["index"] = i

    # 주기: IR 구간 + 바로 다음 Red 구간
    cycles = []
    for w1, w2 in zip(wins[:-1], wins[1:]):
        if w1["led"] == "IR" and w2["led"] == "Red" and w1["usable"] and w2["usable"]:
            cycles.append(make_cycle(w1, w2))
    # 이웃한 모든 짝 (Red→IR 포함)
    pairs = []
    for w1, w2 in zip(wins[:-1], wins[1:]):
        if w1["usable"] and w2["usable"] and w1["led"] != w2["led"]:
            ir, red = (w1, w2) if w1["led"] == "IR" else (w2, w1)
            pairs.append(make_cycle(ir, red))
    return dict(signal=str(signal), off=off_info, v_off=v_off, t=t, v=v, fs=fs, edges=edges,
                windows=wins, cycles=cycles, pairs=pairs)


def ratio(red, ir, key="ac_beat", dc_red=None, dc_ir=None):
    dr = red["dc"] if dc_red is None else dc_red
    di = ir["dc"] if dc_ir is None else dc_ir
    return (red[key] / dr) / (ir[key] / di)


def make_cycle(ir, red):
    c = dict(ir=ir["index"], red=red["index"], ir_win=(ir["start"], ir["end"]), red_win=(red["start"], red["end"]))
    for key in ("ac_beat", "ac_fund", "ac_filt_maxmin", "ac_raw_maxmin"):
        c["R_" + key] = float(ratio(red, ir, key))
    c["R"] = c["R_ac_beat"]
    c["SpO2"] = float(spo2_of(c["R"]))
    # LED를 끈 전압을 빼지 않고, 점등 구간의 전압 그 자체를 DC로 쓴 경우
    c["R_no_off"] = float(ratio(red, ir, dc_red=red["on_mean"], dc_ir=ir["on_mean"]))
    c["SpO2_no_off"] = float(spo2_of(c["R_no_off"]))
    c["bpm_ir"], c["bpm_red"] = ir["bpm"], red["bpm"]
    return c


# ---------------------------------------------------------------- 저장
def fmt(x, d=3):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def save_tables(res, out_dir, tag):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}_windows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window", "led", "start_s", "end_s", "used_s", "on_mean_V", "DC_mV", "AC_beat_mV",
                    "AC_beat_min_mV", "AC_beat_max_mV", "AC_fund_mV", "AC_filt_maxmin_mV", "AC_raw_maxmin_mV",
                    "AC_DC_pct", "n_beats", "BPM", "IBI_SD_ms"])
        for x in res["windows"]:
            if not x["usable"]:
                w.writerow([x["index"], x["led"], fmt(x["start"]), fmt(x["end"]), fmt(x["used_s"], 2),
                            fmt(x["on_mean"], 4), fmt(x["dc"] * 1e3, 1)] + [""] * 10)
                continue
            w.writerow([x["index"], x["led"], fmt(x["start"]), fmt(x["end"]), fmt(x["used_s"], 2),
                        fmt(x["on_mean"], 4), fmt(x["dc"] * 1e3, 1), fmt(x["ac_beat"] * 1e3, 2),
                        fmt(x["ac_beat_min"] * 1e3, 2), fmt(x["ac_beat_max"] * 1e3, 2),
                        fmt(x["ac_fund"] * 1e3, 2), fmt(x["ac_filt_maxmin"] * 1e3, 2),
                        fmt(x["ac_raw_maxmin"] * 1e3, 2), fmt(x["ac_beat"] / x["dc"] * 100, 3),
                        x["n_beats"], fmt(x["bpm"], 1), fmt(x["ibi_sd_ms"], 0)])
    for name in ("cycles", "pairs"):
        with open(out_dir / f"{tag}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["IR_window", "Red_window", "R", "SpO2_pct", "R_fund", "R_filt_maxmin", "R_raw_maxmin",
                        "R_no_off", "SpO2_no_off_pct", "BPM_IR", "BPM_Red"])
            for c in res[name]:
                w.writerow([c["ir"], c["red"], fmt(c["R"]), fmt(c["SpO2"], 1), fmt(c["R_ac_fund"]),
                            fmt(c["R_ac_filt_maxmin"]), fmt(c["R_ac_raw_maxmin"]), fmt(c["R_no_off"]),
                            fmt(c["SpO2_no_off"], 1), fmt(c["bpm_ir"], 1), fmt(c["bpm_red"], 1)])


def summary_lines(res):
    o = res["off"]
    L = [f"신호 파일: {res['signal']}",
         f"V_off = {o['mean']:.4f} V (1초 평균 {o['sec_min']:.4f}-{o['sec_max']:.4f} V, 표준편차 {o['std']*1e3:.2f} mV)",
         f"표본화 {res['fs']:.0f} Sa/s, LED 전환 시각: " + ", ".join(f"{e:.3f}" for e in res["edges"]) + " s"]
    for x in res["windows"]:
        if not x["usable"]:
            L.append(f"  구간 {x['index']} {x['led']:>3} {x['start']:7.2f}~{x['end']:6.2f} s: 안정 구간 {x['used_s']:.1f} s < 3 s, 제외"
                     f" (평균 {x['on_mean']:.4f} V)")
            continue
        L.append(f"  구간 {x['index']} {x['led']:>3} {x['start']:7.2f}~{x['end']:6.2f} s: 평균 {x['on_mean']:.4f} V, "
                 f"DC {x['dc']*1e3:6.1f} mV, AC {x['ac_beat']*1e3:5.2f} mV (박동 {x['n_beats']}개), "
                 f"AC/DC {x['ac_beat']/x['dc']*100:.2f} %, {x['bpm']:.1f} BPM")
    for c in res["cycles"]:
        L.append(f"  주기 IR{c['ir']}+Red{c['red']}: R = {c['R']:.3f}, SpO2 = {c['SpO2']:.1f} %, "
                 f"(V_off 안 뺌: R = {c['R_no_off']:.3f}, SpO2 = {fmt(c['SpO2_no_off'],1)} %)")
    if res["cycles"]:
        r = np.array([c["R"] for c in res["cycles"]])
        s = np.array([c["SpO2"] for c in res["cycles"]])
        L.append(f"  R {r.min():.2f}-{r.max():.2f} (평균 {r.mean():.2f}, 표준편차 {r.std(ddof=1) if len(r)>1 else 0:.2f}), "
                 f"SpO2 {np.nanmin(s):.1f}-{np.nanmax(s):.1f} % (평균 {np.nanmean(s):.1f} %)")
    return L


# ---------------------------------------------------------------- 비교 계산
def sensitivity(signal, off):
    rows = []
    base = analyze(signal, off)
    def add(label, res):
        r = np.array([c["R"] for c in res["cycles"]])
        rows.append((label, r.mean(), r.min(), r.max(), float(spo2_of(r.mean()))))
    add("기준: 0.5-8 Hz, 앞 1.0 s/뒤 0.3 s 제외", base)
    for lo, hi in ((0.5, 4.0), (0.7, 3.5), (0.5, 15.0), (0.3, 8.0)):
        add(f"대역 {lo}-{hi} Hz", analyze(signal, off, low=lo, high=hi))
    for head in (0.5, 2.0, 3.0):
        add(f"전환 직후 {head} s 제외", analyze(signal, off, head=head))
    o = base["off"]
    add(f"V_off = 1초 평균 최소 {o['sec_min']:.4f} V", analyze(signal, off, v_off=o["sec_min"]))
    add(f"V_off = 1초 평균 최대 {o['sec_max']:.4f} V", analyze(signal, off, v_off=o["sec_max"]))
    add("LED 이름을 반대로(--swap)", analyze(signal, off, swap=True))
    return rows


def method_table(res):
    """AC 구하는 방법별 R (주기 평균)."""
    out = []
    names = {"ac_beat": "박동별 골-봉우리의 중앙값 (기준)",
             "ac_fund": "기본 주파수 사인 맞춤의 골-봉우리",
             "ac_filt_maxmin": "필터 후 구간 전체의 최댓값-최솟값",
             "ac_raw_maxmin": "필터 없이 원본 구간의 최댓값-최솟값"}
    for key, label in names.items():
        r = np.array([c["R_" + key] for c in res["cycles"]])
        red = [w[key] for w in res["windows"] if w["usable"] and w["led"] == "Red"]
        ir = [w[key] for w in res["windows"] if w["usable"] and w["led"] == "IR"]
        out.append((label, np.mean(ir) * 1e3, np.mean(red) * 1e3, r.mean(), r.min(), r.max(), float(spo2_of(r.mean()))))
    return out


def causal_vs_zero_phase(res):
    """회로로 만든 1차 RC 고역통과(0.5 Hz)+저역통과(8 Hz)와 PC의 양방향 필터를 같은 파형에 적용해 비교."""
    t, v, fs = res["t"], res["v"], res["fs"]
    b_hp, a_hp = butter(1, LOW, btype="highpass", fs=fs)
    b_lp, a_lp = butter(1, HIGH, btype="lowpass", fs=fs)
    x = v - v[:int(fs)].mean()
    analog = lfilter(b_lp, a_lp, lfilter(b_hp, a_hp, x))
    digital = bandpass(v - v.mean(), fs)          # 파일 전체에 한 번 (계단 포함)
    # 안정 구간마다: 봉우리 시각 차이, 회로 필터 출력으로 구한 AC
    shifts, ac_analog = [], {}
    for w in res["windows"]:
        if not w["usable"]:
            continue
        m = (t >= w["used_start"] + EDGE_GUARD) & (t <= w["used_end"] - EDGE_GUARD)
        ya, yd = analog[m], w["y"][w["guard"]]
        pa, ta_ = beats(ya - ya.mean(), fs)
        pd_, _ = beats(yd, fs)
        for p in pa:
            near = pd_[np.argmin(np.abs(pd_ - p))] if len(pd_) else None
            if near is not None and abs(near - p) < 0.3 * fs:
                shifts.append((p - near) / fs)
        amps = [ya[p] - ya[ta_[ta_ < p][-1]] for p in pa if np.any(ta_ < p)]
        ac_analog[w["index"]] = float(np.median(amps)) if amps else np.nan
    r_analog = []
    for c in res["cycles"]:
        ir, red = res["windows"][c["ir"] - 1], res["windows"][c["red"] - 1]
        r_analog.append((ac_analog[red["index"]] / red["dc"]) / (ac_analog[ir["index"]] / ir["dc"]))
    # 전환 직후 출렁임이 맥동 크기 안으로 줄어드는 시간
    ac_level = np.median([w["ac_beat"] for w in res["windows"] if w["usable"]])
    settle = []
    for e in res["edges"]:
        k = (t > e) & (t < e + 9.5)
        if k.sum() < fs * 5:
            continue
        big = np.flatnonzero(np.abs(analog[k]) > ac_level)
        settle.append((t[k][big[-1]] - e) if len(big) else 0.0)
    step_peak = np.max(np.abs(analog))
    return dict(t=t, analog=analog, digital=digital, shift_ms=float(np.median(shifts) * 1e3),
                settle=settle, step_peak=step_peak, ac_level=ac_level, r_analog=r_analog,
                r_digital=[c["R"] for c in res["cycles"]])


# ---------------------------------------------------------------- 그림
def figures(res, signal, off, fig_dir, failed=None, test=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    C = {"Red": "#c8323c", "IR": "#2a64b0", "grey": "#9aa0a6", "ink": "#222222"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    t, v = res["t"], res["v"]

    # 그림 1: 원본 파형, 구간, V_off, DC
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    ax.plot(t, v, color=C["grey"], lw=0.6, label="CH1 (transition, excluded)")
    shown = set()
    for w in res["windows"]:
        if not w["usable"]:
            continue
        ax.plot(w["t"], w["raw"], color=C[w["led"]], lw=0.7,
                label=f"{w['led']} ON (stable window)" if w["led"] not in shown else None)
        shown.add(w["led"])
        ax.hlines(w["on_mean"], w["used_start"], w["used_end"], color=C["ink"], lw=1, ls="--")
    ax.axhline(res["v_off"], color=C["ink"], lw=1.2)
    ax.text(t[0] + 0.3, res["v_off"] - 0.018, f"LED OFF (off.csv mean) {res['v_off']:.3f} V", fontsize=9)
    for w in res["windows"]:
        if w["usable"] and w["index"] in (3, 4):
            xm = (w["used_start"] + w["used_end"]) / 2
            ax.annotate("", xy=(xm, w["on_mean"]), xytext=(xm, res["v_off"]),
                        arrowprops=dict(arrowstyle="<->", color=C[w["led"]], lw=1.2))
            ax.text(xm + 0.4, (w["on_mean"] + res["v_off"]) / 2, f"DC_{w['led']}\n{w['dc']*1e3:.0f} mV",
                    color=C[w["led"]], fontsize=9, va="center")
    ax.set(xlabel="Time (s)", ylabel="CH1 voltage (V)", ylim=(4.40, 4.96),
           title="Raw waveform: IR and Red alternate every 10 s (red_only.csv)")
    ax.legend(loc="center right", fontsize=8, frameon=False, bbox_to_anchor=(1.0, 0.35))
    ax.grid(alpha=0.25)
    fig.savefig(fig_dir / "fig1_raw_waveform.png", dpi=170)
    plt.close(fig)

    # 그림 2: 필터 후 맥박 (주기 2의 IR과 Red)
    cyc = res["cycles"][1] if len(res["cycles"]) > 1 else res["cycles"][0]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), layout="constrained", sharex=True)
    for ax, idx in zip(axes, (cyc["ir"], cyc["red"])):
        w = res["windows"][idx - 1]
        x = w["t"] - w["t"][0]
        g = w["guard"]
        y = w["y"] * 1e3
        ax.plot(x, y, color=C[w["led"]], lw=0.6, alpha=0.35)
        ax.plot(x[g], y[g], color=C[w["led"]], lw=1.3)
        xg, yg = x[g], y[g]
        ax.scatter(xg[w["peaks"]], yg[w["peaks"]], s=22, color=C[w["led"]], zorder=3, label="peak")
        ax.scatter(xg[w["troughs"]], yg[w["troughs"]], s=22, facecolor="white", edgecolor=C[w["led"]], zorder=3, label="trough")
        ax.set(ylabel="mV", title=f"{w['led']} window {w['index']} ({w['start']:.1f} to {w['end']:.1f} s): "
               f"AC {w['ac_beat']*1e3:.2f} mV (median of {w['n_beats']} beats), {w['bpm']:.1f} BPM")
        ax.grid(alpha=0.25)
    axes[1].set_xlabel("Time within stable window (s)  |  0.5-8 Hz band-pass  |  filled dot = peak, open dot = trough, "
                       "faded = filter edge excluded")
    fig.savefig(fig_dir / "fig2_filtered_pulse.png", dpi=170)
    plt.close(fig)

    # 그림 3: R과 경험식
    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    rr = np.linspace(0.4, 2.0, 200)
    ax.plot(rr, spo2_of(rr), color=C["ink"], lw=1.2, label="SpO2 = -3.3R^2 - 21.1R + 109.6")
    ax.axhspan(95, 99, color="#2e8b57", alpha=0.12, label="healthy adult 95-99 %")
    for c in res["pairs"]:
        ax.scatter(c["R"], c["SpO2"], s=26, facecolor="white", edgecolor=C["grey"], zorder=3)
    for k, c in enumerate(res["cycles"], 1):
        ax.scatter(c["R"], c["SpO2"], s=46, color=C["IR"], zorder=4)
        ax.annotate(f"cycle {k}: R {c['R']:.2f}, {c['SpO2']:.1f} %", (c["R"], c["SpO2"]),
                    xytext=(8, 4) if k != 2 else (-150, -16), textcoords="offset points", fontsize=8.5)
    ax.scatter([], [], s=26, facecolor="white", edgecolor=C["grey"], label="all adjacent IR/Red pairs")
    rs = [c["R"] for c in res["cycles"]]
    ax.set(xlabel="R = (AC/DC)_Red / (AC/DC)_IR", ylabel="educational SpO2 (%)", ylim=(60, 102),
           title=f"{len(rs)} cycles give R {min(rs):.2f}-{max(rs):.2f}, below the 95-99 % band")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(alpha=0.25)
    fig.savefig(fig_dir / "fig3_R_on_calibration.png", dpi=170)
    plt.close(fig)

    # 그림 4: 회로 필터(인과 1차 RC) vs PC 양방향 필터
    cmp = causal_vs_zero_phase(res)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), layout="constrained")
    e = res["edges"][2]
    w_next = [w for w in res["windows"] if w["usable"] and w["start"] >= e - 1e-6][0]
    for ax, (a, b) in zip(axes, ((e - 2.0, e + 4.0), (e + 4.0, e + 7.0))):
        m = (t >= a) & (t <= b)
        ax.plot(t[m], cmp["analog"][m] * 1e3, color="#d98c1f", lw=1.2,
                label="circuit-like: 1st-order RC high-pass 0.5 Hz + low-pass 8 Hz (causal, on the whole record)")
        ax.plot(t[m], cmp["digital"][m] * 1e3, color=C["grey"], lw=1.0, ls="--",
                label="PC filter run over the whole record (step included)")
        k = (w_next["t"] >= a) & (w_next["t"] <= b) & w_next["guard"]
        ax.plot(w_next["t"][k], w_next["y"][k] * 1e3, color=C[w_next["led"]], lw=1.3,
                label="PC filter per stable window (used in this report)")
        ax.grid(alpha=0.25)
        ax.set_ylabel("mV")
    axes[0].axvline(e, color=C["grey"], lw=0.8, ls=":")
    axes[0].set_ylim(-60, 60)
    axes[0].set_title(f"LED switch at {e:.1f} s: the RC filter rings for {np.median(cmp['settle']):.1f} s after it, "
                      f"the forward-backward filter also before it")
    axes[1].set_title(f"Stable window: peaks agree within {abs(cmp['shift_ms']):.0f} ms, "
                      f"the 1st-order low-pass lets more fast noise through")
    axes[1].set_xlabel("Time (s)")
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.savefig(fig_dir / "fig4_hw_vs_digital_filter.png", dpi=170)
    plt.close(fig)

    # 그림 5: 실패한 첫 시도(red_ir_1)와 AC 결합 시험(test)
    if failed is not None and test is not None:
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), layout="constrained")
        tf, vf = failed["t"], failed["v"]
        axes[0].plot(tf, vf, color=C["grey"], lw=0.5)
        axes[0].axhline(failed["v_off"], color=C["ink"], lw=1.2)
        axes[0].text(tf[0] + 0.3, failed["v_off"] - 0.006, f"LED OFF (off.csv) {failed['v_off']:.3f} V", fontsize=9)
        for w in failed["windows"]:
            axes[0].hlines(w["on_mean"], w["start"], w["end"], color=C["ink"], lw=1, ls="--")
        axes[0].set(ylabel="V", title="red_ir_1.csv (first attempt): one LED level sits on the OFF line, the other is only ~40 mV below")
        axes[0].grid(alpha=0.25)
        tt, vt = test["t"], test["v"]
        axes[1].plot(tt, vt * 1e3, color=C["grey"], lw=0.5)
        axes[1].set(xlabel="Time (s)", ylabel="mV",
                    title="test.csv (scope AC coupling): DC is gone and each LED switch leaves a ±50 mV spike")
        axes[1].grid(alpha=0.25)
        fig.savefig(fig_dir / "fig5_failed_attempts.png", dpi=170)
        plt.close(fig)
    return cmp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--signal", default=str(HERE / "data" / "red_only.csv"))
    p.add_argument("--off", default=str(HERE / "data" / "off.csv"))
    p.add_argument("--tag", default="red_only")
    p.add_argument("--swap", action="store_true", help="낮은 전압 구간을 Red로 본다")
    p.add_argument("--no-figures", action="store_true")
    o = p.parse_args()

    res = analyze(o.signal, o.off, swap=o.swap)
    out = HERE / "results"
    save_tables(res, out, o.tag)
    lines = summary_lines(res)

    if o.tag == "red_only" and not o.swap:
        lines.append("\n[AC 구하는 방법별 R, 주기 3개 평균]")
        for label, ir, red, r, rmin, rmax, s in method_table(res):
            lines.append(f"  {label}: AC_IR {ir:.2f} mV, AC_Red {red:.2f} mV, R {r:.3f} ({rmin:.3f}-{rmax:.3f}), SpO2 {s:.1f} %")
        lines.append("\n[처리 조건을 바꿨을 때 R, 주기 3개 평균 (최소-최대)]")
        for label, r, rmin, rmax, s in sensitivity(o.signal, o.off):
            lines.append(f"  {label}: R {r:.3f} ({rmin:.3f}-{rmax:.3f}), SpO2 {fmt(s,1)} %")
        if not o.no_figures:
            failed = analyze(HERE / "data" / "red_ir_1.csv", o.off)
            t_test, v_test = load(HERE / "data" / "test.csv")
            cmp = figures(res, o.signal, o.off, HERE / "figures", failed, dict(t=t_test, v=v_test))
            lines.append("\n[회로(인과) 필터 vs PC(양방향) 필터]")
            lines.append(f"  봉우리 시각 차이(회로 - PC) 중앙값 {cmp['shift_ms']:.0f} ms, 전환 뒤 출렁임이 맥동 크기"
                         f"({cmp['ac_level']*1e3:.1f} mV) 안으로 들어오기까지 "
                         + ", ".join(f"{s:.2f}" for s in cmp["settle"]) + " s, 출렁임 최대 "
                         f"{cmp['step_peak']*1e3:.0f} mV")
            lines.append("  주기별 R: PC 필터 " + ", ".join(f"{r:.3f}" for r in cmp["r_digital"])
                         + " / 회로 필터 " + ", ".join(f"{r:.3f}" for r in cmp["r_analog"]))
    text = "\n".join(lines)
    print(text)
    (out / f"{o.tag}_summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
