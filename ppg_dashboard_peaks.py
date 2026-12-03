"""PPG project: analyze DC-coupled RTB CSVs, then display raw/DC, AC, BPM and educational SpO2.

Put this file beside the TA's waveform.py and filter_example.py.
See: python ppg_dashboard.py --help
"""
import argparse
from pathlib import Path
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import minimize_scalar
from waveform import load
from filter_example import bandpass, spectrum

COLORS = {'red': '#d13d49', 'ir': '#2770b5'}


def get_trace(path):
    t, v = load(path)
    if not (np.isfinite(t).all() and np.isfinite(v).all()):
        raise ValueError(f'{path}: non-finite data')
    dt = np.diff(t)
    if len(dt) < 2 or np.any(dt <= 0):
        raise ValueError(f'{path}: timestamps must increase')
    step = np.median(dt)
    if np.max(np.abs(dt - step)) > 0.03 * step:
        warnings.warn(f'{path}: nonuniform timestamps; interpolating to uniform grid')
        uniform = np.linspace(t[0], t[-1], len(t))
        v = np.interp(uniform, t, v)
        t = uniform
    return t, v


def cut(t, v, a, b):
    mask = (t >= a) & (t < b)
    return t[mask], v[mask]


def segment_analysis(t, v, a, b, opt):
    # Remove the LED switching transition, filter each LED window independently.
    t, v = cut(t, v, a + opt.trim, b - opt.trim)
    if len(t) < 20 or t[-1] - t[0] < 3.0:
        raise ValueError('usable LED window is too short (need at least 3 seconds after trimming)')
    fs = (len(t) - 1) / (t[-1] - t[0])
    if fs <= 2 * opt.high:
        raise ValueError(f'sampling rate {fs:.2f} Hz must exceed {2*opt.high:g} Hz')
    mean = float(np.mean(v))
    filt = bandpass(v - mean, fs, opt.low, opt.high)
    # Ignore an extra half second of filter boundary effects for estimates.
    use = (t >= t[0] + 0.5) & (t <= t[-1] - 0.5)
    x = t[use] - t[use][0]
    y = filt[use]
    if len(y) < 10 or np.ptp(y) < 1e-9:
        raise ValueError('no resolvable pulsation in this window')
    # Find the dominant heart-rate frequency, then fit its fundamental component.
    f_lo, f_hi = max(0.5, opt.low), min(3.0, opt.high)
    if f_lo >= f_hi:
        raise ValueError('filter must overlap the pulse search range (0.5-3 Hz)')
    f, amp = spectrum(y, fs)
    mask = (f >= f_lo) & (f <= f_hi)
    if not mask.any():
        raise ValueError('window too short for pulse-frequency search')
    initial = f[mask][np.argmax(amp[mask])]
    delta = fs / len(y)
    def fit(freq):
        w = 2 * np.pi * freq * x
        mat = np.column_stack((np.sin(w), np.cos(w), np.ones_like(w)))
        coef = np.linalg.lstsq(mat, y, rcond=None)[0]
        return np.mean((y - mat @ coef)**2), coef
    left, right = max(f_lo, initial - delta), min(f_hi, initial + delta)
    freq = float(minimize_scalar(lambda ff: fit(ff)[0], bounds=(left, right),
                                 method='bounded', options={'xatol': 1e-5}).x)
    err, coef = fit(freq)
    ac = float(2 * np.hypot(coef[0], coef[1]))
    if not np.isfinite(ac) or ac <= 1e-9:
        raise ValueError('no measurable fitted pulse')
    phase = 2 * np.pi * freq * (t - t[use][0])
    fundamental = coef[0] * np.sin(phase) + coef[1] * np.cos(phase)
    quality = float(1 - err / max(np.var(y), 1e-20))
    # Mark measured local maxima of the band-pass waveform, not the fitted sine.
    # The dominant pulse frequency guides spacing to reduce double detections.
    # Exclude filter edge regions and reject small noise peaks using prominence.
    min_distance = max(1, int(round(0.60 * fs / freq)))
    robust_range = float(np.percentile(y, 95) - np.percentile(y, 5))
    prominence = max(0.15 * robust_range, 1e-9)
    measured_peaks, _ = find_peaks(y, distance=min_distance, prominence=prominence)
    peaks = np.flatnonzero(use)[measured_peaks]
    return dict(t=t, raw=v, filtered=filt, fundamental=fundamental,
                peaks=peaks, mean=mean, ac=ac, p2p=float(np.ptp(y)),
                bpm=60 * freq, quality=quality, a=a, b=b, fs=fs)


def intervals(t, opt):
    if opt.red_range is not None or opt.ir_range is not None:
        if not opt.red_range or not opt.ir_range:
            raise ValueError('specify both --red-range and --ir-range')
        out = [('red', a, b) for a, b in opt.red_range] + [('ir', a, b) for a, b in opt.ir_range]
    else:
        origin = t[0] if opt.origin is None else opt.origin
        # origin is an actual CSV timestamp at the start of the first named LED.
        k0 = int(np.floor((t[0] - origin) / opt.switch))
        k1 = int(np.ceil((t[-1] - origin) / opt.switch))
        order = (opt.first, 'red' if opt.first == 'ir' else 'ir')
        out = [(order[k % 2], origin + k * opt.switch, origin + (k+1) * opt.switch)
               for k in range(k0, k1)]
    return sorted(out, key=lambda z: z[1])


def off_for(t, v, opt, index):
    if opt.off_file:
        path = opt.off_file[0] if len(opt.off_file) == 1 else opt.off_file[index]
        ot, ov = get_trace(path)
        if opt.off_range:
            ot, ov = cut(ot, ov, *opt.off_range)
        if len(ov) < 2:
            raise ValueError('LED OFF window has no data')
        return float(np.mean(ov))
    if opt.off_voltage:
        return float(opt.off_voltage[0] if len(opt.off_voltage) == 1 else opt.off_voltage[index])
    if opt.off_range:
        ot, ov = cut(t, v, *opt.off_range)
        if len(ov) < 2:
            raise ValueError('LED OFF window has no data')
        return float(np.mean(ov))
    return np.nan


def analyze(path, opt, index):
    t, v = get_trace(path)
    off = off_for(t, v, opt, index)
    groups = {'red': [], 'ir': []}
    notes = []
    for name, a, b in intervals(t, opt):
        # Only analyze complete/near-complete alternating windows or manual windows.
        if b <= a:
            raise ValueError('each LED window end must exceed start')
        if a < t[0] - 0.05 or b > t[-1] + 0.05:
            notes.append(f'Skipped incomplete {name} window {a:.2f} to {b:.2f} s')
            continue
        if opt.off_range and not opt.off_file and not opt.off_voltage:
            oa, ob = opt.off_range
            if max(a, oa) < min(b, ob):
                notes.append(f'Skipped {name} window overlapping LED OFF')
                continue
        try:
            item = segment_analysis(t, v, a, b, opt)
        except ValueError as exc:
            notes.append(f'Skipped {name} {a:.2f} to {b:.2f}: {exc}')
            continue
        item['dc'] = off - item['mean']
        groups[name].append(item)
    if not all(groups.values()):
        raise ValueError('need at least one usable Red and one usable IR window. Check time axis, LED order, origin and ranges.')
    summary = {}
    for name, items in groups.items():
        s = {key: float(np.median([item[key] for item in items]))
             for key in ('mean', 'dc', 'ac', 'p2p', 'bpm', 'quality')}
        s['ratio'] = s['ac'] / s['dc'] if np.isfinite(s['dc']) and s['dc'] > 0 else np.nan
        s['count'] = len(items)
        summary[name] = s
        if s['quality'] < 0.25:
            notes.append(f'{name}: weak fundamental fit; inspect signal')
    red, ir = summary['red'], summary['ir']
    r = red['ratio'] / ir['ratio'] if np.isfinite(ir['ratio']) and ir['ratio'] > 0 else np.nan
    spo2 = -3.3*r*r - 21.1*r + 109.6 if np.isfinite(r) and 0.4 <= r <= 3.4 else np.nan
    if not np.isfinite(off):
        notes.append('No LED OFF reference: DC, R and SpO2 unavailable')
    elif not all(np.isfinite(s['ratio']) for s in summary.values()):
        notes.append('Nonpositive DC: check OFF level, LED labels and coupling')
    if np.isfinite(r) and not np.isfinite(spo2):
        notes.append('R outside calibration range 0.4-3.4; SpO2 not reported')
    if abs(red['bpm'] - ir['bpm']) > 10:
        notes.append('Red/IR BPM differ by >10; inspect motion/noise/LED assignment')
    return dict(path=path, t=t, v=v, off=off, groups=groups, s=summary,
                r=r, spo2=spo2, notes=notes)


def fmt(value, digits=2, scale=1):
    return f'{value*scale:.{digits}f}' if np.isfinite(value) else 'N/A'


def print_result(result, i):
    print(f'\nRun {i}: {result["path"]}')
    print(f'LED OFF: {fmt(result["off"], 4)} V')
    for name, s in result['s'].items():
        print(f'{name.upper():3}  windows={s["count"]}  mean={fmt(s["mean"],4)} V  '
              f'DC={fmt(s["dc"],2,1000)} mV  AC={fmt(s["ac"],2,1000)} mV  '
              f'AC/DC={fmt(s["ratio"],3,100)} %  BPM={fmt(s["bpm"],1)}  '
              f'filtered P-P={fmt(s["p2p"],2,1000)} mV')
    print(f'R={fmt(result["r"],3)}  educational SpO2={fmt(result["spo2"],1)} %')
    for note in result['notes']:
        print('Note:', note)


def draw(results, opt):
    shown = results[opt.show_run - 1]
    fig = plt.figure(figsize=(14, 8.5), layout='constrained')
    fig.suptitle(f'PPG / Pulse Oximetry   |   Run {opt.show_run}: {Path(shown["path"]).name}', fontsize=15, weight='bold')
    gs = fig.add_gridspec(3, 2, width_ratios=(2.5, 1.5), height_ratios=(1.2, 1, 1))
    raw = fig.add_subplot(gs[0, 0])
    red_ax = fig.add_subplot(gs[1, 0])
    ir_ax = fig.add_subplot(gs[2, 0])
    info = fig.add_subplot(gs[:2, 1])
    trials = fig.add_subplot(gs[2, 1])
    t, v = shown['t'], shown['v']
    raw.plot(t, v, color='#a5a9af', lw=0.7, label='Original CH1')
    for name, items in shown['groups'].items():
        for k, item in enumerate(items):
            tt, vv = cut(t, v, item['a'], item['b'])
            raw.plot(tt, vv, color=COLORS[name], lw=0.85, label=name.upper() if k == 0 else None)
            raw.hlines(item['mean'], item['t'][0], item['t'][-1], color=COLORS[name], linestyle='--', linewidth=1.0)
    if np.isfinite(shown['off']):
        raw.text(0.01, 0.97, f'LED OFF reference: {shown["off"]:.4f} V', transform=raw.transAxes,
                 va='top', fontsize=8, bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
    raw.set(title='01  Raw waveform / DC (dashed: segment mean)', xlabel='Time (s)', ylabel='CH1 (V)')
    raw.legend(loc='lower right', fontsize=8, ncol=3)
    for name, axis in [('red', red_ax), ('ir', ir_ax)]:
        items = shown['groups'][name]
        mid = shown['s'][name]
        # Representative window closest to the median AC estimate.
        item = min(items, key=lambda x: abs(x['ac'] - mid['ac']))
        x = item['t'] - item['t'][0]
        axis.plot(x, item['filtered']*1000, color=COLORS[name], lw=1.4, label='Band-pass')
        peaks = item['peaks']
        axis.scatter(x[peaks], item['filtered'][peaks]*1000, s=40,
                     color=COLORS[name], edgecolors='white', linewidths=.8,
                     zorder=5, label='Detected peaks')
        axis.set(title=f'02  {name.upper()} pulse  |  median AC {mid["ac"]*1000:.2f} mV  /  {mid["bpm"]:.1f} BPM',
                 xlabel='Time within stable LED window (s)', ylabel='AC (mV)')
        axis.legend(loc='upper right', fontsize=8)
    info.axis('off')
    info.set_title('03  AC / DC / pulse rate / oxygen estimate', loc='left', fontsize=12, weight='bold')
    red, ir = shown['s']['red'], shown['s']['ir']
    rows = [['ON mean (V)', fmt(red['mean'],4), fmt(ir['mean'],4)],
            ['DC (mV)', fmt(red['dc'],2,1000), fmt(ir['dc'],2,1000)],
            ['AC (mV)', fmt(red['ac'],2,1000), fmt(ir['ac'],2,1000)],
            ['AC/DC (%)', fmt(red['ratio'],3,100), fmt(ir['ratio'],3,100)],
            ['Pulse (BPM)', fmt(red['bpm'],1), fmt(ir['bpm'],1)],
            ['Windows', str(red['count']), str(ir['count'])]]
    table = info.table(cellText=rows, colLabels=['Quantity', 'RED', 'IR'], cellLoc='center', bbox=[0, .39, 1, .56], colWidths=[.44,.28,.28])
    table.auto_set_font_size(False); table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#dddddd')
        if row == 0:
            cell.set_facecolor('#edf0f4'); cell.set_text_props(weight='bold')
        if row == 0 and col in (1,2): cell.set_text_props(color=COLORS['red' if col == 1 else 'ir'])
    info.text(.01, .31, f'R = {fmt(shown["r"],3)}', fontsize=13, weight='bold')
    info.text(.01, .20, f'SpO2 = {fmt(shown["spo2"],1)}' + (' %' if np.isfinite(shown['spo2']) else ''), fontsize=21, weight='bold')
    info.text(.01, .11, 'Educational calibration (R: 0.4-3.4)\nNot a medical measurement.', fontsize=9, color='#555555')
    info.text(.01, .015, 'Review terminal warnings and verify LED timing.' if shown['notes'] else 'AC: fitted fundamental peak-to-peak; medians across windows.', fontsize=8, color='#555555')
    xs = np.arange(1, len(results)+1)
    yy = np.array([r['spo2'] for r in results])
    valid = np.isfinite(yy)
    trials.scatter(xs[valid], yy[valid], s=36, color='#2770b5')
    for x, y in zip(xs[valid], yy[valid]):
        trials.annotate(f'{y:.1f}', (x,y), xytext=(0,6), textcoords='offset points', ha='center', fontsize=8)
    if valid.any():
        med = float(np.median(yy[valid]))
        trials.axhline(med, ls='--', lw=1, color='#888888')
        trials.set_title(f'04  SpO2 across runs | median {med:.1f}%', fontsize=10)
        lo, hi = min(95., float(np.min(yy[valid]))-6), max(100., float(np.max(yy[valid]))+6)
        trials.set_ylim(lo, hi)
    else:
        trials.text(.5,.5,'No valid SpO2 estimate', transform=trials.transAxes, ha='center')
        trials.set_title('04  SpO2 across runs')
    trials.set(xlabel='Measurement run', ylabel='SpO2 (%)', xticks=xs, xlim=(.5, max(1.5,len(xs)+.5)))
    for axis in [raw, red_ax, ir_ax, trials]: axis.grid(alpha=.20)
    if opt.save:
        fig.savefig(opt.save, dpi=170)
        print(f'\nSaved figure: {opt.save}')
    if not opt.no_show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='+', help='DC-coupled CSV file(s), one per run')
    off = p.add_mutually_exclusive_group()
    off.add_argument('--off-file', nargs='+', help='separate LED-OFF CSV(s): one shared or one per run')
    off.add_argument('--off-voltage', type=float, nargs='+', help='measured LED-OFF voltage(s), in V')
    p.add_argument('--off-range', type=float, nargs=2, metavar=('START','END'), help='actual CSV time range for LED OFF (in OFF file if given; otherwise in main file)')
    p.add_argument('--first', type=str.lower, choices=['ir','red'], default='ir', help='first LED at origin (default IR)')
    p.add_argument('--switch', type=float, default=10., help='LED duration, seconds (default 10)')
    p.add_argument('--origin', type=float, help='actual CSV time of start of first LED window; default first sample')
    p.add_argument('--red-range', type=float, nargs=2, action='append', metavar=('START','END'), help='manual Red interval in CSV seconds (repeat as needed)')
    p.add_argument('--ir-range', type=float, nargs=2, action='append', metavar=('START','END'), help='manual IR interval in CSV seconds (repeat as needed)')
    p.add_argument('--trim', type=float, default=1., help='seconds discarded at each end of LED window (default 1)')
    p.add_argument('--low', type=float, default=.5)
    p.add_argument('--high', type=float, default=8.)
    p.add_argument('--show-run', type=int, default=1, help='which run to show as waveform (default 1)')
    p.add_argument('--save', help='output PNG filename')
    p.add_argument('--no-show', action='store_true', help='do not open plot window (use with --save)')
    opt = p.parse_args()
    if opt.switch <= 0 or opt.trim < 0 or not (0 < opt.low < opt.high): p.error('invalid switch/trim/filter parameters')
    if not 1 <= opt.show_run <= len(opt.files): p.error('--show-run is out of range')
    if opt.off_voltage and opt.off_range: p.error('do not combine --off-voltage and --off-range')
    for vals in (opt.off_file, opt.off_voltage):
        if vals is not None and len(vals) not in (1,len(opt.files)): p.error('provide one OFF reference or one per run')
    if opt.off_range and opt.off_range[0] >= opt.off_range[1]: p.error('invalid OFF range')
    try:
        results = [analyze(path, opt, i) for i,path in enumerate(opt.files)]
        for i, result in enumerate(results, 1): print_result(result,i)
        draw(results,opt)
    except (ValueError, OSError) as exc:
        p.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
