"""
Quick visualization runner for all captured data.
Run from the project root:

    python run_visualizations.py

Shows all three visualization types for every capture found in data/.
Press any key / close the window to advance to the next plot.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

import utils.save_adc_data as sd
import utils.utility as utility
from utils.singlechip_raw_data_reader_example import TI_PROCESSOR

from src.visualization.plot_2d_time_power import plot_2d_time_power
from src.visualization.plot_beamform import plot_beamform
from src.visualization.plot_heatmap import plot_heatmaps

CONFIG      = 'scripts/1843_config_lowres'
DATA_ROOT   = 'data'
MAX_RANGE   = 2.0

CAPTURES = [
    ('attentive',  'sitting_still_rep01'),
    ('attentive',  'writing_rep01'),
    ('distracted', 'fidgeting_rep01'),
    ('distracted', 'head_nodding_rep01'),
    ('distracted', 'phone_rep01'),
    ('active',     'hand_raising_rep01'),
    ('active',     'standing_up_rep01'),
]


def load_bin(label, exp_name, chirp_dict):
    exp_path = os.path.join(DATA_ROOT, label)
    json_dir  = 'scripts'
    processor = TI_PROCESSOR()
    mmwave_dict, setup_dict, _, _ = sd.process_json_files(
        json_dir, chirp_dict, exp_path, exp_name)
    raw = processor.rawDataReader(
        setup_dict, mmwave_dict, os.path.join(exp_path, exp_name), 'tmp_rdc.mat')
    adc = np.stack(raw, axis=-1)
    adc = np.reshape(adc, (adc.shape[0], adc.shape[1], adc.shape[2], adc.shape[3]))
    return adc


def main():
    chirp_dict = utility.read_radar_params(CONFIG + '.lua')
    print(f"Range resolution : {chirp_dict['range_res']:.4f} m")
    print(f"Frame rate       : {1000/chirp_dict['periodicity']:.1f} Hz")
    print(f"Frames per file  : {int(chirp_dict['num_frames'])}")
    print()

    for label, exp_name in CAPTURES:
        bin_path = os.path.join(DATA_ROOT, label, exp_name + '_Raw_0.bin')
        if not os.path.exists(bin_path):
            print(f"  [skip] {label}/{exp_name}  (file not found)")
            continue

        print(f"=== {label} / {exp_name} ===")
        try:
            adc = load_bin(label, exp_name, chirp_dict)
            print(f"  Loaded shape: {adc.shape}  (frames, chirps, rx, samples)")
        except Exception as e:
            print(f"  [ERROR loading] {e}")
            continue

        title = f'{label} — {exp_name}'

        print("  >> 2D Time-Power plot …")
        try:
            plot_2d_time_power(adc, chirp_dict, title=title, max_range=MAX_RANGE)
        except Exception as e:
            print(f"  [plot error] {e}")

        print("  >> Beamform plot …")
        try:
            plot_beamform(adc, chirp_dict, title=title, max_range=MAX_RANGE, show_3d=True)
        except Exception as e:
            print(f"  [plot error] {e}")

        print("  >> Heatmap suite …")
        try:
            plot_heatmaps(adc, chirp_dict, title=title, max_range=MAX_RANGE)
        except Exception as e:
            print(f"  [plot error] {e}")

        print()


if __name__ == '__main__':
    main()
