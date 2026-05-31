"""
Batch-generate and save all three visualization types for radar recordings.

Scans data/ for *_Raw_0.bin files and writes PNGs to figures/:

    figures/
      attentive/
        sitting_still_rep01/
          time_power.png
          heatmap.png
          beamform.png
        ...
      distracted/ ...
      active/ ...

Run from the project root:
    python scripts/generate_all_plots.py                        # summary mode (rep01/08/15)
    python scripts/generate_all_plots.py --all                  # every rep
    python scripts/generate_all_plots.py --rep 03               # one rep across all gestures
    python scripts/generate_all_plots.py --gesture fidgeting     # all reps of one gesture
    python scripts/generate_all_plots.py --gesture fidgeting --rep 03
    python scripts/generate_all_plots.py --label distracted
    python scripts/generate_all_plots.py --force
    python scripts/generate_all_plots.py --dry_run
"""

import os
import sys
import re
import argparse
import time
import datetime
from collections import defaultdict
import numpy as np

# Must be set before any pyplot import so plt.show() inside visualization
# modules becomes a no-op during batch saving.
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.save_adc_data as sd
import utils.utility as utility
from utils.singlechip_raw_data_reader_example import TI_PROCESSOR

from src.processing.doppler import get_mti_alpha
from src.visualization.plot_2d_time_power import plot_2d_time_power
from src.visualization.plot_beamform import plot_beamform
from src.visualization.plot_heatmap import plot_heatmaps

import matplotlib.pyplot as plt

CONFIG       = 'scripts/1843_config_lowres'
DATA_ROOT    = 'data'
FIG_ROOT     = 'figures'
MAX_RANGE    = 2.0
LABELS       = ['attentive', 'distracted', 'active']
PLOT_FILES   = ('time_power.png', 'heatmap.png', 'beamform.png')
SUMMARY_REPS = [1, 8, 15]

_BIN_RE = re.compile(r'^(.+)_rep(\d+)_Raw_0\.bin$', re.IGNORECASE)


# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Batch-generate and save radar visualization plots.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--all',       action='store_true',
                   help='Generate plots for every rep (overrides default summary mode)')
    p.add_argument('--rep',       type=str, default=None, metavar='NN',
                   help='Generate plots for one specific rep (e.g. 03) across all gestures')
    p.add_argument('--gesture',   type=str, default=None,
                   help='Process only this gesture (e.g. fidgeting)')
    p.add_argument('--label',     type=str, default=None, choices=LABELS,
                   help='Process only this class folder')
    p.add_argument('--force',     action='store_true',
                   help='Regenerate plots even if they already exist')
    p.add_argument('--dry_run',   action='store_true',
                   help='Print what would be generated without actually doing it')
    p.add_argument('--config',    type=str, default=CONFIG,
                   help='Radar config path without .lua suffix')
    p.add_argument('--data',      type=str, default=DATA_ROOT,
                   help='Root data directory')
    p.add_argument('--out',       type=str, default=FIG_ROOT,
                   help='Root output directory for figures')
    p.add_argument('--max_range', type=float, default=MAX_RANGE,
                   help='Range gate in metres (default 2.0)')
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────

def scan_gestures(data_root, label):
    """Return dict: gesture_name -> sorted list of rep numbers (ints)."""
    label_dir = os.path.join(data_root, label)
    gestures = defaultdict(list)
    if not os.path.isdir(label_dir):
        return {}
    for fname in os.listdir(label_dir):
        m = _BIN_RE.match(fname)
        if m:
            gestures[m.group(1)].append(int(m.group(2)))
    return {g: sorted(reps) for g, reps in gestures.items()}


def _closest_rep(available, target):
    """Return (actual_rep, is_fallback) for target against available sorted list."""
    if target in available:
        return target, False
    if not available:
        return None, False
    return min(available, key=lambda r: abs(r - target)), True


def build_work_list(data_root, label_filter, gesture_filter, rep_filter, mode_all):
    """
    Build the ordered list of recordings to process.

    Each item is a dict:
        label, gesture, rep_num (actual file), target_rep (display rep),
        exp_name, warning (str or None)
    Also returns a list of warning strings emitted during planning.
    """
    work     = []
    warnings = []

    for label in LABELS:
        if label_filter and label != label_filter:
            continue
        gestures = scan_gestures(data_root, label)
        for gesture, available_reps in sorted(gestures.items()):
            if gesture_filter and gesture != gesture_filter:
                continue

            if rep_filter is not None:
                # --rep NN: one specific rep; silently skip if missing
                if rep_filter in available_reps:
                    work.append({
                        'label': label, 'gesture': gesture,
                        'rep_num': rep_filter, 'target_rep': rep_filter,
                        'exp_name': f'{gesture}_rep{rep_filter:02d}',
                        'warning': None,
                    })

            elif mode_all:
                for rep in available_reps:
                    work.append({
                        'label': label, 'gesture': gesture,
                        'rep_num': rep, 'target_rep': rep,
                        'exp_name': f'{gesture}_rep{rep:02d}',
                        'warning': None,
                    })

            else:
                # Default summary mode: rep01, rep08, rep15 with fallback
                for target in SUMMARY_REPS:
                    actual, is_fallback = _closest_rep(available_reps, target)
                    if actual is None:
                        continue
                    warn_msg = None
                    if is_fallback:
                        warn_msg = (
                            f'WARNING: rep{target:02d} not found for {gesture}, '
                            f'using rep{actual:02d} instead'
                        )
                        warnings.append(warn_msg)
                    work.append({
                        'label': label, 'gesture': gesture,
                        'rep_num': actual, 'target_rep': target,
                        'exp_name': f'{gesture}_rep{actual:02d}',
                        'warning': warn_msg,
                    })

    return work, warnings


# ─────────────────────────────────────────────────────────────────────────────

def all_plots_exist(out_dir):
    return all(os.path.exists(os.path.join(out_dir, f)) for f in PLOT_FILES)


def load_bin(label, exp_name, chirp_dict, data_root):
    exp_path = os.path.join(data_root, label)
    mmwave_dict, setup_dict, _, _ = sd.process_json_files(
        'scripts', chirp_dict, exp_path, exp_name)
    processor = TI_PROCESSOR()
    raw = processor.rawDataReader(
        setup_dict, mmwave_dict, os.path.join(exp_path, exp_name), 'tmp_rdc.mat')
    adc = np.stack(raw, axis=-1)
    return adc.reshape(adc.shape[0], adc.shape[1], adc.shape[2], adc.shape[3])


def process_item(item, args, chirp_dict, log_lines):
    """
    Generate all three plots for one work item.

    Returns (status, n_new, n_skipped, failures)
        status   : 'ok' | 'fail' | 'skip'
        n_new    : plots actually written
        n_skipped: plots skipped (already existed)
        failures : list of (plot_type, error_str)
    """
    label    = item['label']
    exp_name = item['exp_name']
    gesture  = item['gesture']
    out_dir  = os.path.join(args.out, label, exp_name)
    title    = f'{label} — {exp_name}'

    # ── Entire recording already cached ──────────────────────────────────────
    if not args.force and all_plots_exist(out_dir):
        msg = f'[skip] {label}/{exp_name}  (all plots exist — use --force to redo)'
        print(msg)
        log_lines.append(msg)
        return 'skip', 0, len(PLOT_FILES), []

    alpha = get_mti_alpha(gesture)

    # ── Dry-run: just print what would happen ─────────────────────────────────
    if args.dry_run:
        for plot_file in PLOT_FILES:
            path = os.path.join(out_dir, plot_file)
            if args.force or not os.path.exists(path):
                msg = f'Would generate: {path}'
                print(msg)
                log_lines.append(msg)
        return 'ok', 0, 0, []

    # ── Load binary data ──────────────────────────────────────────────────────
    print(f'Processing {label}/{exp_name}  (MTI alpha={alpha})... ', end='', flush=True)
    log_lines.append(f'Processing {label}/{exp_name}  (alpha={alpha})')

    try:
        adc = load_bin(label, exp_name, chirp_dict, args.data)
    except Exception as e:
        msg = f'LOAD ERROR: {e}'
        print(msg)
        log_lines.append(f'  {msg}')
        return 'fail', 0, 0, [('load', str(e))]

    os.makedirs(out_dir, exist_ok=True)
    n_new    = 0
    n_skip   = 0
    failures = []

    # ── Time-Power ────────────────────────────────────────────────────────────
    tp_path = os.path.join(out_dir, 'time_power.png')
    if args.force or not os.path.exists(tp_path):
        try:
            plot_2d_time_power(adc, chirp_dict, title=title,
                               max_range=args.max_range, save_path=tp_path, alpha=alpha)
            n_new += 1
        except Exception as e:
            print(f'\n  [time_power error] {e}')
            log_lines.append(f'  time_power ERROR: {e}')
            failures.append(('time_power', str(e)))
        finally:
            plt.close('all')
    else:
        n_skip += 1

    # ── Heatmap suite ─────────────────────────────────────────────────────────
    hm_path = os.path.join(out_dir, 'heatmap.png')
    if args.force or not os.path.exists(hm_path):
        try:
            plot_heatmaps(adc, chirp_dict, title=title,
                          max_range=args.max_range, save_path=hm_path, alpha=alpha)
            n_new += 1
        except Exception as e:
            print(f'\n  [heatmap error] {e}')
            log_lines.append(f'  heatmap ERROR: {e}')
            failures.append(('heatmap', str(e)))
        finally:
            plt.close('all')
    else:
        n_skip += 1

    # ── Beamform ──────────────────────────────────────────────────────────────
    bf_path = os.path.join(out_dir, 'beamform.png')
    if args.force or not os.path.exists(bf_path):
        try:
            plot_beamform(adc, chirp_dict, title=title,
                          max_range=args.max_range, save_path=bf_path, alpha=alpha)
            n_new += 1
        except Exception as e:
            print(f'\n  [beamform error] {e}')
            log_lines.append(f'  beamform ERROR: {e}')
            failures.append(('beamform', str(e)))
        finally:
            plt.close('all')
    else:
        n_skip += 1

    print('done')
    status = 'fail' if failures else 'ok'
    return status, n_new, n_skip, failures


# ─────────────────────────────────────────────────────────────────────────────

def _print_summary_table(results, work_list, args, elapsed,
                          total_plots, total_skipped, n_failures, n_warnings):
    """
    results: label -> gesture -> target_rep -> 'ok'|'fail'|'skip'
    """
    SEP = '=' * 48

    print()
    print('PLOT GENERATION COMPLETE')
    print(SEP)

    labels_to_show = [l for l in LABELS if not args.label or l == args.label]
    target_reps    = sorted({item['target_rep'] for item in work_list})

    if args.all:
        # Compact per-gesture counts for --all mode
        for label in labels_to_show:
            if label not in results:
                continue
            print(f' {label}:')
            for gesture in sorted(results[label]):
                if args.gesture and gesture != args.gesture:
                    continue
                rep_results = results[label][gesture]
                n_ok   = sum(1 for s in rep_results.values() if s in ('ok', 'skip'))
                n_fail = sum(1 for s in rep_results.values() if s == 'fail')
                status = '\u2713' if n_fail == 0 else f'{n_fail} \u2717'
                print(f'   {gesture:<20}  {n_ok} reps  {status}')
    else:
        # Detailed per-rep columns (summary/--rep mode)
        for label in labels_to_show:
            if label not in results:
                continue
            print(f' {label}:')
            for gesture in sorted(results[label]):
                if args.gesture and gesture != args.gesture:
                    continue
                row = f'   {gesture:<20}'
                for rep in target_reps:
                    s = results[label][gesture].get(rep)
                    if s in ('ok', 'skip'):
                        row += f'  rep{rep:02d} \u2713'
                    elif s == 'fail':
                        row += f'  rep{rep:02d} \u2717'
                    else:
                        row += f'  rep{rep:02d} -'
                print(row)

    print(SEP)
    print(f' Total: {total_plots} plots generated in {elapsed:.1f} seconds')
    print(f' Skipped: {total_skipped} | Failed: {n_failures} | Warnings: {n_warnings}')


def _save_log(log_lines, out_root, warnings, failures, elapsed):
    os.makedirs(out_root, exist_ok=True)
    log_path = os.path.join(out_root, 'generation_log.txt')
    with open(log_path, 'w') as fh:
        fh.write(f'Plot generation log — {datetime.datetime.now()}\n')
        fh.write('=' * 60 + '\n\n')
        for line in log_lines:
            fh.write(line + '\n')
        if warnings:
            fh.write('\nWARNINGS:\n')
            for w in warnings:
                fh.write(f'  {w}\n')
        if failures:
            fh.write('\nFAILURES:\n')
            for lbl, exp, plot_type, err in failures:
                fh.write(f'  {lbl}/{exp} [{plot_type}]: {err}\n')
        fh.write(f'\nTotal elapsed: {elapsed:.1f}s\n')


# ─────────────────────────────────────────────────────────────────────────────

def main():
    args       = parse_args()
    rep_filter = int(args.rep) if args.rep is not None else None

    chirp_dict = utility.read_radar_params(args.config + '.lua')

    work_list, build_warnings = build_work_list(
        args.data, args.label, args.gesture, rep_filter, args.all)

    if not work_list:
        print('No recordings found matching the given filters.')
        return

    # Print fallback warnings up front
    for w in build_warnings:
        print(w)
    if build_warnings:
        print()

    if args.all:
        mode_str = 'ALL reps'
    elif rep_filter is not None:
        mode_str = f'rep{rep_filter:02d} only'
    else:
        mode_str = 'summary (rep01 / rep08 / rep15)'

    print(f'Mode: {mode_str}  |  {len(work_list)} recording(s) to process')
    if args.dry_run:
        print('[DRY RUN — no files will be written]')
    print()

    start_time    = time.time()
    log_lines     = []
    failures_list = []  # (label, exp_name, plot_type, err)
    total_new     = 0
    total_skipped = 0

    # results[label][gesture][target_rep] = 'ok' | 'fail' | 'skip'
    results = defaultdict(lambda: defaultdict(dict))

    for item in work_list:
        label      = item['label']
        gesture    = item['gesture']
        target_rep = item['target_rep']
        exp_name   = item['exp_name']

        status, n_new, n_skip, failures = process_item(
            item, args, chirp_dict, log_lines)

        total_new     += n_new
        total_skipped += n_skip
        results[label][gesture][target_rep] = status

        for plot_type, err in failures:
            failures_list.append((label, exp_name, plot_type, err))

    elapsed = time.time() - start_time

    _print_summary_table(
        results, work_list, args, elapsed,
        total_new, total_skipped, len(failures_list), len(build_warnings))

    if failures_list:
        print()
        print(f'{len(failures_list)} failure(s):')
        for lbl, exp, plot_type, err in failures_list:
            print(f'  {lbl}/{exp} [{plot_type}]: {err}')

    _save_log(log_lines, args.out, build_warnings, failures_list, elapsed)


if __name__ == '__main__':
    main()
