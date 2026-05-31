"""
2D Time-Power Visualization
============================
Three panels:
  1. Range-Time Map  — x=frame (time), y=range bin, color=power (dB)
  2. Phase Signal    — unwrapped slow-time phase vs frame index
  3. Doppler-Time    — Doppler spectrum at peak range bin across frames

Usage (raw binary):
    python src/visualization/plot_2d_time_power.py \
        --config scripts/1843_config_lowres \
        --exp_name sitting_still_rep01 \
        --label attentive

Usage (pre-saved .npy, shape (frames, chirps, rx, adc_samples)):
    python src/visualization/plot_2d_time_power.py --npy data/attentive/sitting_still_rep01.npy
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.processing.range_fft import rangefft
from src.processing.doppler import mti_filter, doppler_fft, get_mti_alpha
from src.processing.phase_extraction import extract_phase


# ──────────────────────────────────────────────────────────────────────────────
# Data loader
# ──────────────────────────────────────────────────────────────────────────────

def load_data(args):
    if args.npy:
        import utils.utility as utility
        chirp_dict = utility.read_radar_params(args.config + '.lua')
        adc_data = np.load(args.npy)
        return adc_data, chirp_dict

    import utils.save_adc_data as sd
    import utils.utility as utility
    from utils.singlechip_raw_data_reader_example import TI_PROCESSOR

    current_dir = os.getcwd()
    exp_path = os.path.join(current_dir, 'data', args.label)
    json_dir  = os.path.join(current_dir, 'scripts')

    chirp_dict = utility.read_radar_params(args.config + '.lua')
    processor  = TI_PROCESSOR()
    mmwave_dict, setup_dict, _, _ = sd.process_json_files(json_dir, chirp_dict, exp_path, args.exp_name)
    adc_raw = processor.rawDataReader(setup_dict, mmwave_dict,
                                      os.path.join(exp_path, args.exp_name), 'tmp_rdc.mat')
    adc_data = np.stack(adc_raw, axis=-1)
    adc_data = np.reshape(adc_data, (adc_data.shape[0], adc_data.shape[1],
                                     adc_data.shape[2], adc_data.shape[3]))
    return adc_data, chirp_dict


# ──────────────────────────────────────────────────────────────────────────────
# Main plot
# ──────────────────────────────────────────────────────────────────────────────

def plot_2d_time_power(adc_data, chirp_dict, title='', max_range=2.0, save_path=None, alpha=None):
    """
    Parameters
    ----------
    adc_data   : (frames, chirps, rx, adc_samples)
    chirp_dict : dict from read_radar_params
    alpha      : float | None  MTI coefficient; None = auto-detect from title/exp_name
    """
    range_res  = chirp_dict['range_res']
    fs         = 1.0 / (chirp_dict['periodicity'] * 1e-3)  # Hz
    num_frames = adc_data.shape[0]

    if alpha is None:
        alpha = 0.8

    # ── Processing ────────────────────────────────────────────────────────────
    fft_data    = rangefft(adc_data)                        # (F, C, RX, R)
    fft_data    = mti_filter(fft_data, alpha=alpha)
    phase, rbin = extract_phase(fft_data)                   # (F,)
    rd_map      = doppler_fft(fft_data)                     # (F, D, R)

    # Power map: mean over chirps and RX  →  (F, R)
    power_map = np.mean(np.abs(fft_data) ** 2, axis=(1, 2))

    # Truncate range to max_range
    max_bin  = int(max_range / range_res)
    power_db = 10 * np.log10(power_map[:, :max_bin] + 1e-10)   # (F, R_trunc)

    # Range and time axes
    ranges = np.arange(max_bin) * range_res                  # metres
    times  = np.arange(num_frames) / fs                      # seconds

    # Doppler-time at peak range bin (wrapped to max_range)
    rbin_clipped   = min(rbin, max_bin - 1)
    doppler_slice  = rd_map[:, :, rbin_clipped]              # (F, D)
    doppler_db     = 10 * np.log10(doppler_slice + 1e-10)
    num_doppler    = doppler_db.shape[1]
    doppler_bins   = np.fft.fftshift(np.fft.fftfreq(num_doppler, d=1.0 / fs))

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f'2D Time–Power Analysis  {title}', fontsize=13, fontweight='bold')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    # 1. Range-Time map
    ax1 = fig.add_subplot(gs[0, :])
    im1 = ax1.imshow(
        power_db.T,                     # (R, F) → range on y, time on x
        aspect='auto',
        origin='lower',
        extent=[times[0], times[-1], ranges[0], ranges[-1]],
        cmap='viridis',
    )
    ax1.axhline(rbin_clipped * range_res, color='red', linewidth=1.2,
                linestyle='--', label=f'Peak bin ({rbin_clipped * range_res:.2f} m)')
    fig.colorbar(im1, ax=ax1, label='Power (dB)')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Range (m)')
    ax1.set_title('Range–Time Power Map')
    ax1.legend(loc='upper right', fontsize=8)

    # 2. Phase signal vs time
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(times, phase, color='steelblue', linewidth=0.9)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Phase (rad)')
    ax2.set_title(f'Slow-Time Phase  (range bin {rbin})')
    ax2.grid(True, alpha=0.4)

    # 3. Doppler-Time map at peak range bin
    ax3 = fig.add_subplot(gs[1, 1])
    im3 = ax3.imshow(
        doppler_db.T,                   # (D, F)
        aspect='auto',
        origin='lower',
        extent=[times[0], times[-1], doppler_bins[0], doppler_bins[-1]],
        cmap='plasma',
    )
    fig.colorbar(im3, ax=ax3, label='Power (dB)')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Doppler bin (Hz)')
    ax3.set_title(f'Doppler–Time  (range bin {rbin_clipped})')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',    type=str, default='scripts/1843_config_lowres')
    p.add_argument('--exp_name',  type=str, default='sitting_still_rep01')
    p.add_argument('--label',     type=str, default='attentive')
    p.add_argument('--npy',       type=str, default=None,
                   help='Path to .npy file (frames,chirps,rx,samples). Skips binary loader.')
    p.add_argument('--max_range', type=float, default=2.0)
    p.add_argument('--save',      type=str, default=None, help='Save figure to this path')
    p.add_argument('--alpha',     type=float, default=None,
                   help='MTI filter coefficient (0–1). Default: auto-detect from gesture name.')
    return p.parse_args()


if __name__ == '__main__':
    import re
    args = parse_args()
    adc_data, chirp_dict = load_data(args)
    label = args.npy or f'{args.label}/{args.exp_name}'

    if args.alpha is not None:
        alpha = args.alpha
    else:
        gesture_stem = re.sub(r'_rep\d+$', '', args.exp_name, flags=re.IGNORECASE)
        alpha = get_mti_alpha(gesture_stem)
    print(f'MTI alpha = {alpha}  (gesture: {args.exp_name})')

    plot_2d_time_power(adc_data, chirp_dict, title=label,
                       max_range=args.max_range, save_path=args.save, alpha=alpha)
