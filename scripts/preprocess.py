"""
Preprocess all raw .bin captures to .npy format.

Scans every data/{label}/ subdirectory for files matching *_Raw_0.bin,
reads them with TI_PROCESSOR, and saves the ADC cube as a .npy array.

Output shape: (frames, chirps, rx, adc_samples)   dtype: complex64

Saved as:  data/{label}/{exp_name}.npy
  e.g.  data/attentive/sitting_still_rep01_Raw_0.bin
        → data/attentive/sitting_still_rep01.npy

Usage (from project root):
    python scripts/preprocess.py
    python scripts/preprocess.py --config scripts/1843_config_lowres
    python scripts/preprocess.py --overwrite    # re-process even if .npy exists
"""

import os
import sys
import argparse
import numpy as np

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import utils.save_adc_data as sd
import utils.utility as utility
from utils.singlechip_raw_data_reader_example import TI_PROCESSOR

LABELS    = ['attentive', 'distracted', 'active']
DATA_ROOT = 'data'
JSON_DIR  = 'scripts'

# Assumption: all captures in this project used *_Raw_0.bin as the single bin file.
# TI DCA1000 names files <exp_name>_Raw_0.bin, <exp_name>_Raw_1.bin, … when
# a recording spans multiple files. We only expect file index 0 here.
BIN_SUFFIX = '_Raw_0.bin'


def load_bin(exp_path, exp_name, chirp_dict):
    """
    Load one binary capture and return the ADC cube.

    Parameters
    ----------
    exp_path   : str   absolute path to the label folder (e.g. data/attentive)
    exp_name   : str   recording stem (e.g. sitting_still_rep01)
    chirp_dict : dict  from utility.read_radar_params

    Returns
    -------
    adc_data : np.ndarray  shape (frames, chirps, rx, adc_samples), complex64
    """
    mmwave_dict, setup_dict, _, _ = sd.process_json_files(
        JSON_DIR, chirp_dict, exp_path, exp_name
    )

    processor = TI_PROCESSOR()
    raw = processor.rawDataReader(
        setup_dict, mmwave_dict,
        os.path.join(exp_path, exp_name),
        'tmp_rdc.mat'           # not actually written; arg required by API
    )

    # raw is returned as a 1-element tuple (rawData,) where rawData is a list
    # of per-frame arrays shaped (chirps, rx, adc_samples).
    # np.stack turns it into (1, frames, chirps, rx, adc_samples) then reshape
    # drops the outer singleton.
    adc = np.stack(raw, axis=-1)
    adc = np.reshape(adc, (adc.shape[0], adc.shape[1], adc.shape[2], adc.shape[3]))
    return adc.astype(np.complex64)


def preprocess_all(config, overwrite=False):
    chirp_dict = utility.read_radar_params(config + '.lua')

    print(f"Config          : {config}.lua")
    print(f"  Range res     : {chirp_dict['range_res']:.4f} m")
    print(f"  Frame rate    : {1000.0 / chirp_dict['periodicity']:.1f} Hz")
    print(f"  Frames / file : {int(chirp_dict['num_frames'])}")
    print(f"  Chirps / frame: {int(chirp_dict['chirp_loops'] * chirp_dict['num_tx'])}")
    print(f"  RX channels   : {int(chirp_dict['num_rx'])}")
    print(f"  ADC samples   : {int(chirp_dict['samples_per_chirp'])}")
    print()

    total_saved = 0
    total_skip  = 0
    total_error = 0

    for label in LABELS:
        label_dir = os.path.join(DATA_ROOT, label)
        if not os.path.isdir(label_dir):
            print(f"[skip]  {label_dir}  (directory not found)")
            continue

        bin_files = sorted(
            f for f in os.listdir(label_dir) if f.endswith(BIN_SUFFIX)
        )

        if not bin_files:
            print(f"[skip]  {label}/  (no *{BIN_SUFFIX} files)")
            continue

        print(f"── {label}/ ──────────────────────────────")
        for fname in bin_files:
            # Strip the suffix to recover the experiment stem
            exp_name = fname[: -len(BIN_SUFFIX)]
            npy_path = os.path.join(label_dir, exp_name + '.npy')

            if os.path.exists(npy_path) and not overwrite:
                print(f"  [exists]  {exp_name}.npy  (use --overwrite to redo)")
                total_skip += 1
                continue

            print(f"  Processing  {fname}  …", end='', flush=True)
            try:
                adc = load_bin(label_dir, exp_name, chirp_dict)
                np.save(npy_path, adc)
                print(f"  saved  {adc.shape}  → {exp_name}.npy")
                total_saved += 1
            except Exception as exc:
                print(f"\n  [ERROR]  {exc}")
                total_error += 1

        print()

    print("─" * 50)
    print(f"Done.  saved={total_saved}  skipped={total_skip}  errors={total_error}")


def parse_args():
    p = argparse.ArgumentParser(description='Convert .bin radar captures to .npy')
    p.add_argument('--config',    type=str, default='scripts/1843_config_lowres',
                   help='Lua config path without .lua extension')
    p.add_argument('--overwrite', action='store_true',
                   help='Re-process even if .npy already exists')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    preprocess_all(config=args.config, overwrite=args.overwrite)
