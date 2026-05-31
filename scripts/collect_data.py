"""
Guided data collection for the radar attention detection dataset.

Run from the project root:
    python scripts/collect_data.py                          # full session
    python scripts/collect_data.py --dry_run                # simulate without radar
    python scripts/collect_data.py --label attentive        # one class only
    python scripts/collect_data.py --gesture fidgeting      # one gesture only
    python scripts/collect_data.py --start_rep 05           # resume from rep 05
    python scripts/collect_data.py --skip_existing          # skip already-saved reps
"""

import os
import sys
import re
import time
import argparse
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

CONFIG          = 'scripts/1843_config_lowres'
RECORD_SCRIPT   = 'scripts/1843_record.lua'
DATA_ROOT       = 'data'
FIG_ROOT        = 'figures'
TOTAL_REPS      = 15
TARGET_DURATION = 5.0   # seconds
MIN_RANGE_M     = 0.3
MAX_RANGE_M     = 0.8

GESTURE_LABEL = {
    'sitting_still': 'attentive',
    'writing':       'attentive',
    'fidgeting':     'distracted',
    'head_nodding':  'distracted',
    'phone':         'distracted',
    'hand_raising':  'active',
    'standing_up':   'active',
}

# Ordered for natural session flow (static -> dynamic)
GESTURE_ORDER = [
    'sitting_still', 'writing',
    'fidgeting', 'head_nodding', 'phone',
    'hand_raising', 'standing_up',
]

GESTURE_INSTRUCTIONS = {
    'sitting_still': 'Sit completely still. Breathe normally. Do not move.',
    'writing':       'Write naturally on paper continuously for 5 seconds.',
    'fidgeting':     ('Tap fingers, shift in seat, move hands CONTINUOUSLY '
                      'for the full 5 seconds. Do not stop moving.'),
    'head_nodding':  'Nod your head slowly and naturally for 5 seconds.',
    'phone':         'Hold phone and scroll/type naturally for 5 seconds.',
    'hand_raising':  ('Raise one hand fully above your head and hold, '
                      'then lower. Repeat for 5 seconds.'),
    'standing_up':   ('Start seated, stand up fully, sit back down. '
                      'Repeat for 5 seconds.'),
}

LABEL_ORDER = ['attentive', 'distracted', 'active']


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Guided radar data collection session.')
    p.add_argument('--label',         type=str, default=None,
                   choices=['attentive', 'distracted', 'active'],
                   help='Collect only this attention class.')
    p.add_argument('--gesture',       type=str, default=None,
                   choices=list(GESTURE_LABEL.keys()),
                   help='Collect only this gesture.')
    p.add_argument('--start_rep',     type=str, default='01',
                   help='Start from this rep number, zero-padded (e.g. 05).')
    p.add_argument('--skip_existing', action='store_true',
                   help='Automatically skip reps whose .bin file already exists.')
    p.add_argument('--force',         action='store_true',
                   help='Overwrite existing files without prompting.')
    p.add_argument('--dry_run',       action='store_true',
                   help='Simulate full session without triggering the radar.')
    p.add_argument('--config',        type=str, default=CONFIG,
                   help='Radar config path without .lua suffix.')
    p.add_argument('--num_reps',      type=int, default=TOTAL_REPS,
                   help=f'Reps per gesture (default {TOTAL_REPS}).')
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def progress_bar(done, total, width=36):
    if total == 0:
        return '[' + ' ' * width + '] 0/0'
    filled = int(width * done / total)
    bar = '=' * filled + ('>' if filled < width else '') + ' ' * max(0, width - filled - 1)
    pct = 100 * done // total
    return f'[{bar}] {done}/{total} ({pct}%)'


def bin_path(label, exp_name):
    return os.path.join(DATA_ROOT, label, f'{exp_name}_Raw_0.bin')


def bad_path(label, exp_name):
    return os.path.join(DATA_ROOT, label, f'{exp_name}_BAD_Raw_0.bin')


def recording_exists(label, exp_name):
    """True if a valid (non-BAD) bin file exists for this recording."""
    return os.path.isfile(bin_path(label, exp_name))


def make_5s_config(config_path, target_frames):
    """
    Return path to a temp copy of the lua config with NUM_FRAMES patched
    to produce exactly target_frames.  Caller must delete when done.
    """
    lua_src = config_path + '.lua'
    with open(lua_src, 'r') as f:
        content = f.read()
    content = re.sub(r'NUM_FRAMES\s*=\s*\d+',
                     f'NUM_FRAMES = {target_frames}', content)
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.lua',
                                     delete=False, encoding='utf-8')
    tmp.write(content)
    tmp.close()
    return tmp.name


def countdown(seconds=3):
    for i in range(seconds, 0, -1):
        print(f'  Recording in {i}...', end='\r', flush=True)
        time.sleep(1)
    print('  GO!                    ', flush=True)


def validate_range(label, exp_name, chirp_dict):
    """
    Load the saved recording and return the peak range in metres.
    Returns None on load failure.
    """
    try:
        import utils.save_adc_data as sd
        from utils.singlechip_raw_data_reader_example import TI_PROCESSOR
        from src.processing.range_fft import rangefft
        import numpy as np

        exp_path = os.path.join(DATA_ROOT, label)
        mmwave_dict, setup_dict, _, _ = sd.process_json_files(
            'scripts', chirp_dict, exp_path, exp_name)
        processor = TI_PROCESSOR()
        raw = processor.rawDataReader(
            setup_dict, mmwave_dict,
            os.path.join(exp_path, exp_name), 'tmp_rdc.mat')
        adc = np.stack(raw, axis=-1)
        adc = adc.reshape(adc.shape[0], adc.shape[1],
                          adc.shape[2], adc.shape[3])

        fft_data = rangefft(adc)              # (F, C, RX, R)
        power = np.mean(np.abs(fft_data) ** 2, axis=(0, 1, 2))  # (R,)
        peak_bin = int(np.argmax(power))
        return peak_bin * chirp_dict['range_res']
    except Exception as e:
        print(f'  [validation error] {e}')
        return None


def save_preview(label, exp_name, chirp_dict, alpha):
    """Generate and save a time-power preview without displaying it."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import utils.save_adc_data as sd
        from utils.singlechip_raw_data_reader_example import TI_PROCESSOR
        from src.visualization.plot_2d_time_power import plot_2d_time_power
        import numpy as np

        exp_path = os.path.join(DATA_ROOT, label)
        mmwave_dict, setup_dict, _, _ = sd.process_json_files(
            'scripts', chirp_dict, exp_path, exp_name)
        processor = TI_PROCESSOR()
        raw = processor.rawDataReader(
            setup_dict, mmwave_dict,
            os.path.join(exp_path, exp_name), 'tmp_rdc.mat')
        adc = np.stack(raw, axis=-1)
        adc = adc.reshape(adc.shape[0], adc.shape[1],
                          adc.shape[2], adc.shape[3])

        fig_dir = os.path.join(FIG_ROOT, label, exp_name)
        os.makedirs(fig_dir, exist_ok=True)
        fig_path = os.path.join(fig_dir, 'time_power.png')

        plot_2d_time_power(adc, chirp_dict,
                           title=f'{label} - {exp_name}',
                           max_range=2.0,
                           save_path=fig_path,
                           alpha=alpha)
        import matplotlib.pyplot as plt
        plt.close('all')
        return fig_path
    except Exception as e:
        print(f'  [preview error] {e}')
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Core session logic
# ─────────────────────────────────────────────────────────────────────────────

def do_capture(label, exp_name, radar_obj, tmp_config, dry_run):
    """Trigger one recording.  Returns True on success."""
    os.makedirs(os.path.join(DATA_ROOT, label), exist_ok=True)

    if dry_run:
        print(f'  [DRY RUN] Simulating {TARGET_DURATION:.0f}s capture...', flush=True)
        time.sleep(min(TARGET_DURATION, 2.0))   # shortened sleep in dry-run
        # Create a tiny placeholder file so file-existence checks work
        dest = bin_path(label, exp_name)
        with open(dest, 'wb') as f:
            f.write(b'\x00' * 256)
        print(f'  [DRY RUN] Placeholder saved: {dest}')
        return True

    try:
        exp_path = os.path.join(os.getcwd(), DATA_ROOT, label)
        record_script = os.path.join(os.getcwd(), RECORD_SCRIPT)
        radar_obj.mmwave_config(tmp_config)
        radar_obj.mmwave_capture(exp_name, exp_path, record_script)
        return True
    except Exception as e:
        print(f'  [capture error] {e}')
        return False


def ask(prompt, valid):
    """Prompt until the user types one of the valid single-character answers."""
    while True:
        ans = input(prompt).strip().lower()
        if ans in valid:
            return ans
        print(f'  Please enter one of: {", ".join(valid)}')


def collect_gesture(gesture, chirp_dict, radar_obj, tmp_config,
                    args, start_rep, overall_counter, overall_total):
    """
    Run the full rep loop for one gesture.
    Returns dict with keys 'good', 'bad', 'skipped'.
    overall_counter is a one-element list so we can mutate it across calls.
    """
    label  = GESTURE_LABEL[gesture]
    alpha  = _get_alpha(gesture)
    result = {'good': 0, 'bad': 0, 'skipped': 0}

    rep = start_rep
    while rep <= args.num_reps:
        exp_name = f'{gesture}_rep{rep:02d}'

        # ── Skip if file already exists ──────────────────────────────────────
        if args.skip_existing and recording_exists(label, exp_name):
            print(f'  [skip] {exp_name} already exists.')
            result['good'] += 1
            overall_counter[0] += 1
            rep += 1
            continue

        # ── Header ────────────────────────────────────────────────────────────
        print()
        print('=' * 60)
        print(f'  NEXT: {label} / {gesture} -- rep {rep:02d}/{args.num_reps:02d}')
        print('=' * 60)
        print(f'  INSTRUCTION: {GESTURE_INSTRUCTIONS[gesture]}')
        print(f'  REMINDER:    Stay 0.3-0.8m from the radar before starting.')
        print(f'  PROGRESS:    {progress_bar(overall_counter[0], overall_total)}')
        print()

        # ── Ready prompt ──────────────────────────────────────────────────────
        try:
            input('  Press ENTER when ready (Ctrl+C to abort)... ')
        except KeyboardInterrupt:
            print('\n\n  Session interrupted by user.')
            raise

        # ── Countdown + capture ───────────────────────────────────────────────
        countdown(3)

        success = do_capture(label, exp_name, radar_obj, tmp_config, args.dry_run)
        if not success:
            print(f'  Capture failed for {exp_name}. Skipping rep.')
            rep += 1
            continue

        print(f'  Recording complete. Saved as {exp_name}')

        # Wait for DCA1000 to finish flushing all frames to disk
        if not args.dry_run:
            time.sleep(2.0)

        # ── Range validation ─────────────────────────────────────────────────
        if not args.dry_run:
            peak_m = validate_range(label, exp_name, chirp_dict)
            if peak_m is not None:
                in_range = MIN_RANGE_M <= peak_m <= MAX_RANGE_M
                if in_range:
                    print(f'  Range check OK: peak at {peak_m:.2f}m '
                          f'(target {MIN_RANGE_M}-{MAX_RANGE_M}m)')
                else:
                    print(f'  WARNING: Peak detected at {peak_m:.2f}m -- '
                          f'subject may be too far / too close.')
                    print(f'  Recommended range: {MIN_RANGE_M}-{MAX_RANGE_M}m.')
                    redo = ask('  Redo this rep? (y/n): ', ['y', 'n'])
                    if redo == 'y':
                        # Overwrite existing file on redo
                        continue   # rep counter not advanced

        # ── Quick preview ─────────────────────────────────────────────────────
        if not args.dry_run:
            fig_path = save_preview(label, exp_name, chirp_dict, alpha)
            if fig_path:
                print(f'  Preview saved: {fig_path}')
        else:
            print(f'  [DRY RUN] Skipping preview generation.')

        # ── Quality check ─────────────────────────────────────────────────────
        print()
        quality = ask('  Quality check -- was the recording good? (y/n/r): ',
                      ['y', 'n', 'r'])

        if quality == 'y':
            result['good'] += 1
            overall_counter[0] += 1
            rep += 1

        elif quality == 'n':
            src = bin_path(label, exp_name)
            dst = bad_path(label, exp_name)
            if os.path.isfile(src):
                os.rename(src, dst)
                print(f'  Marked as bad: {os.path.basename(dst)}')
            result['bad'] += 1
            overall_counter[0] += 1
            rep += 1

        else:   # 'r'
            print('  Redoing this rep...')
            # Remove the failed file before retrying
            src = bin_path(label, exp_name)
            if os.path.isfile(src):
                os.remove(src)
            # rep counter not advanced

    return result


def _get_alpha(gesture):
    from src.processing.doppler import get_mti_alpha
    return get_mti_alpha(gesture)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Load radar params ─────────────────────────────────────────────────────
    import utils.utility as utility
    chirp_dict = utility.read_radar_params(args.config + '.lua')

    fs              = 1000.0 / chirp_dict['periodicity']
    target_frames   = int(round(TARGET_DURATION * fs))
    actual_duration = target_frames / fs

    print()
    print('  Radar Data Collection Session')
    print('  ' + '-' * 40)
    print(f'  Config        : {args.config}.lua')
    print(f'  Frame rate    : {fs:.1f} Hz')
    print(f'  Target frames : {target_frames}  ({actual_duration:.2f}s)')
    print(f'  Range res     : {chirp_dict["range_res"]:.4f} m')
    print(f'  Reps/gesture  : {args.num_reps}')
    if args.dry_run:
        print('  Mode          : DRY RUN (no radar)')
    print()

    # ── Build gesture list ────────────────────────────────────────────────────
    gestures = []
    for g in GESTURE_ORDER:
        if args.gesture and g != args.gesture:
            continue
        lbl = GESTURE_LABEL[g]
        if args.label and lbl != args.label:
            continue
        gestures.append(g)

    if not gestures:
        print('No gestures selected. Check --label and --gesture filters.')
        return

    start_rep = int(args.start_rep)
    # Remaining reps from start_rep onward
    reps_remaining = args.num_reps - start_rep + 1
    overall_total   = len(gestures) * reps_remaining
    overall_counter = [0]   # mutable so collect_gesture can increment it

    print(f'  Gestures to collect : {", ".join(gestures)}')
    print(f'  Starting at rep     : {start_rep:02d}')
    print(f'  Total recordings    : {overall_total}')
    print()

    # ── Init radar (once, unless dry_run) ────────────────────────────────────
    radar_obj  = None
    tmp_config = None
    if not args.dry_run:
        try:
            from utils.radar import radar
            print('  Connecting to mmWave Studio...')
            radar_obj = radar()
            print('  Connected.')
        except Exception as e:
            print(f'  ERROR: Could not connect to radar: {e}')
            print('  Use --dry_run to test without hardware.')
            return

        # Create a patched lua with the right NUM_FRAMES for 5s
        tmp_config = make_5s_config(args.config, target_frames)
        print(f'  Temp config written with NUM_FRAMES={target_frames}')
    print()

    # ── Session loop ──────────────────────────────────────────────────────────
    session_results = {}   # gesture -> {'good', 'bad', 'skipped'}

    try:
        for gesture in gestures:
            res = collect_gesture(
                gesture, chirp_dict, radar_obj, tmp_config,
                args, start_rep, overall_counter, overall_total)
            session_results[gesture] = res

            good  = res['good']
            total = args.num_reps - start_rep + 1
            print()
            print(f'  --- Gesture "{gesture}" complete: '
                  f'{good}/{total} good recordings ---')
            print()

    except KeyboardInterrupt:
        print('\n  Session interrupted. Progress so far:')

    finally:
        # Clean up temp lua file
        if tmp_config and os.path.isfile(tmp_config):
            os.remove(tmp_config)

    # ── Final summary ─────────────────────────────────────────────────────────
    print()
    print('=' * 60)
    print('  SESSION COMPLETE')
    print('=' * 60)

    total_good = 0
    for lbl in LABEL_ORDER:
        label_gestures = [g for g in gestures if GESTURE_LABEL[g] == lbl]
        if not label_gestures:
            continue
        parts = []
        for g in label_gestures:
            if g not in session_results:
                parts.append(f'{g} --/--')
                continue
            r = session_results[g]
            good  = r['good']
            total = args.num_reps - start_rep + 1
            flag  = '[OK]' if good == total else f'[{total - good} bad]'
            parts.append(f'{g} {good}/{total} {flag}')
            total_good += good
        print(f'  {lbl:<12}: {("  ".join(parts))}')

    est_samples = total_good * 10
    print()
    print(f'  Total: {total_good} recordings | '
          f'Estimated training samples: ~{est_samples}')
    print()


if __name__ == '__main__':
    main()
