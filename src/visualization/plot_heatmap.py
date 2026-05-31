"""
Heatmap Visualization
======================
Three panels per recording:

  1. Range–Time heatmap     x=time (s), y=range (m), color=power (dB)
  2. Range–Doppler heatmap  x=range (m), y=Doppler (Hz), color=power (dB) — mean over frames
  3. Micro-Doppler spectrogram  STFT of slow-time phase from peak range bin

Processing pipeline applied before plotting:
    raw ADC  →  Range FFT  →  MTI filter  →  range gate [0, max_range]

Usage (from project root):
    python src/visualization/plot_heatmap.py --label attentive --exp_name sitting_still_rep01
    python src/visualization/plot_heatmap.py --label active    --exp_name hand_raising_rep01  --per_frame
    python src/visualization/plot_heatmap.py --npy data/attentive/sitting_still_rep01.npy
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
from src.processing.spectrogram import compute_spectrogram


# ─────────────────────────────────────────────────────────────────────────────
# Data loader
# ─────────────────────────────────────────────────────────────────────────────

def load_bin(label, exp_name, config, root=''):
    """
    Load a raw .bin capture and return the ADC cube.

    Parameters
    ----------
    label    : str   folder name under data/ (attentive / distracted / active)
    exp_name : str   recording stem, e.g. 'sitting_still_rep01'
    config   : str   Lua config path without .lua suffix
    root     : str   project root; defaults to cwd

    Returns
    -------
    adc_data   : np.ndarray  (frames, chirps, rx, adc_samples), complex64
    chirp_dict : dict        radar parameters from utility.read_radar_params
    """
    import utils.save_adc_data as sd
    import utils.utility as utility
    from utils.singlechip_raw_data_reader_example import TI_PROCESSOR

    if not root:
        root = os.getcwd()

    exp_path   = os.path.join(root, 'data', label)
    json_dir   = os.path.join(root, 'scripts')
    chirp_dict = utility.read_radar_params(os.path.join(root, config + '.lua'))

    mmwave_dict, setup_dict, _, _ = sd.process_json_files(
        json_dir, chirp_dict, exp_path, exp_name
    )
    processor = TI_PROCESSOR()
    raw = processor.rawDataReader(
        setup_dict, mmwave_dict,
        os.path.join(exp_path, exp_name),
        'tmp_rdc.mat'
    )
    # raw = (list_of_frame_arrays,)  — each frame: (chirps, rx, adc_samples)
    adc = np.stack(raw, axis=-1)
    adc = np.reshape(adc, (adc.shape[0], adc.shape[1], adc.shape[2], adc.shape[3]))
    return adc.astype(np.complex64), chirp_dict


def load_npy(npy_path, config, root=''):
    """Load a pre-saved .npy cube and return (adc_data, chirp_dict)."""
    import utils.utility as utility
    if not root:
        root = os.getcwd()
    chirp_dict = utility.read_radar_params(os.path.join(root, config + '.lua'))
    return np.load(npy_path).astype(np.complex64), chirp_dict


# ─────────────────────────────────────────────────────────────────────────────
# Processing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _process(adc_data, chirp_dict, max_range, alpha=None):
    """
    Run the standard processing chain and return everything needed for plotting.

    Parameters
    ----------
    alpha : float | None
        MTI filter coefficient.  None = auto-detect from the caller's gesture
        name (handled before calling this function).

    Returns a dict with keys:
        ranges, times, fs,
        rt_db   : (frames, range_bins)  range-time power in dB
        rd_db   : (doppler_bins, range_bins)  mean range-doppler in dB
        doppler_hz : (doppler_bins,)
        spec_f, spec_t, Sxx_db : spectrogram of peak-bin phase
        peak_range_m : float  range of peak energy bin in metres
    """
    range_res  = chirp_dict['range_res']
    fs         = 1.0 / (chirp_dict['periodicity'] * 1e-3)   # Hz
    num_frames = adc_data.shape[0]

    if alpha is None:
        alpha = 0.8  # caller should resolve this before calling _process

    # Range FFT + clutter removal
    fft_data = rangefft(adc_data)        # (F, C, RX, R)
    fft_data = mti_filter(fft_data, alpha=alpha)

    # Range gate: keep only 0 … max_range
    max_bin  = max(1, int(max_range / range_res))
    fft_gate = fft_data[:, :, :, :max_bin]   # (F, C, RX, R_gate)

    ranges = np.arange(max_bin) * range_res   # metres
    times  = np.arange(num_frames) / fs       # seconds

    # Range-Time: mean power over chirps and RX  →  (F, R_gate)
    power    = np.mean(np.abs(fft_gate) ** 2, axis=(1, 2))
    rt_db    = 10 * np.log10(power + 1e-10)

    # Range-Doppler: Doppler FFT, mean over frames  →  (D, R_gate)
    rd_map   = doppler_fft(fft_gate)                          # (F, D, R_gate)
    rd_mean  = np.mean(rd_map, axis=0)                        # (D, R_gate)
    rd_db    = 10 * np.log10(rd_mean + 1e-10)

    num_d       = rd_db.shape[0]
    doppler_hz  = np.fft.fftshift(np.fft.fftfreq(num_d, d=1.0 / fs))

    # Phase at peak range bin within the gate
    phase, rbin = extract_phase(fft_gate)
    peak_range_m = rbin * range_res

    spec_f, spec_t, Sxx = compute_spectrogram(phase, fs=fs)
    Sxx_db = 10 * np.log10(Sxx + 1e-10)

    return dict(
        ranges=ranges, times=times, fs=fs,
        rt_db=rt_db,
        rd_map=rd_map, rd_db=rd_db, doppler_hz=doppler_hz,
        spec_f=spec_f, spec_t=spec_t, Sxx_db=Sxx_db,
        peak_range_m=peak_range_m, rbin=rbin,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main plot function
# ─────────────────────────────────────────────────────────────────────────────

def plot_heatmaps(adc_data, chirp_dict, title='', max_range=1.5,
                  show_per_frame=False, save_path=None, alpha=None):
    """
    Plot three heatmap panels for one radar recording.

    Parameters
    ----------
    adc_data      : np.ndarray  (frames, chirps, rx, adc_samples)
    chirp_dict    : dict        from utility.read_radar_params
    title         : str         figure suptitle
    max_range     : float       range gate in metres (default 1.5 m)
    show_per_frame: bool        add a row showing individual RD frames
    save_path     : str | None  if given, save figure to this path
    alpha         : float | None  MTI coefficient; None = auto from title/exp_name
    """
    d = _process(adc_data, chirp_dict, max_range, alpha=alpha)

    # ── Layout ────────────────────────────────────────────────────────────────
    if show_per_frame:
        n_frames = min(3, adc_data.shape[0])
        fig = plt.figure(figsize=(16, 11))
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.35)
        gs2 = gridspec.GridSpecFromSubplotSpec(1, n_frames, subplot_spec=gs[1, :],
                                               wspace=0.35)
    else:
        fig = plt.figure(figsize=(16, 5))
        gs  = gridspec.GridSpec(1, 3, figure=fig, hspace=0.4, wspace=0.35)

    fig.suptitle(title or 'Radar Heatmaps', fontsize=13, fontweight='bold')

    # ── Panel 1: Range–Time ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(
        d['rt_db'].T,                  # (R, F) → range on y-axis, time on x-axis
        aspect='auto',
        origin='lower',
        extent=[d['times'][0], d['times'][-1], d['ranges'][0], d['ranges'][-1]],
        cmap='magma',
    )
    ax1.axhline(d['peak_range_m'], color='lime', linewidth=1.0, linestyle='--',
                label=f"peak {d['peak_range_m']:.2f} m")
    fig.colorbar(im1, ax=ax1, label='Power (dB)')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Range (m)')
    ax1.set_title('Range–Time')
    ax1.legend(loc='upper right', fontsize=7)

    # ── Panel 2: Range–Doppler ────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(
        d['rd_db'],
        aspect='auto',
        origin='lower',
        extent=[d['ranges'][0], d['ranges'][-1],
                d['doppler_hz'][0], d['doppler_hz'][-1]],
        cmap='hot',
    )
    ax2.axhline(0, color='cyan', linewidth=0.8, linestyle='--', alpha=0.6)
    fig.colorbar(im2, ax=ax2, label='Power (dB)')
    ax2.set_xlabel('Range (m)')
    ax2.set_ylabel('Doppler (Hz)')
    ax2.set_title('Range–Doppler (mean over frames)')

    # ── Panel 3: Micro-Doppler spectrogram ────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.pcolormesh(d['spec_t'], d['spec_f'], d['Sxx_db'],
                         cmap='inferno', shading='gouraud')
    fig.colorbar(im3, ax=ax3, label='Power (dB)')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Frequency (Hz)')
    ax3.set_title(f"Micro-Doppler (bin {d['rbin']} = {d['peak_range_m']:.2f} m)")

    # ── Optional row: individual RD frames ────────────────────────────────────
    if show_per_frame:
        n_frames = min(3, adc_data.shape[0])
        for fi in range(n_frames):
            ax = fig.add_subplot(gs2[fi])
            frame_db = 10 * np.log10(d['rd_map'][fi] + 1e-10)
            im = ax.imshow(
                frame_db,
                aspect='auto', origin='lower',
                extent=[d['ranges'][0], d['ranges'][-1],
                        d['doppler_hz'][0], d['doppler_hz'][-1]],
                cmap='hot',
            )
            fig.colorbar(im, ax=ax, label='dB', shrink=0.8)
            ax.set_title(f'Frame {fi}', fontsize=9)
            ax.set_xlabel('Range (m)', fontsize=8)
            ax.set_ylabel('Doppler (Hz)', fontsize=8)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Heatmap visualizations for a radar capture')
    p.add_argument('--config',    type=str, default='scripts/1843_config_lowres',
                   help='Lua config path without .lua suffix')
    p.add_argument('--exp_name',  type=str, default='sitting_still_rep01')
    p.add_argument('--label',     type=str, default='attentive',
                   choices=['attentive', 'distracted', 'active'])
    p.add_argument('--npy',       type=str, default=None,
                   help='Load from .npy instead of .bin (overrides --label/--exp_name)')
    p.add_argument('--max_range', type=float, default=1.5,
                   help='Range gate in metres (default 1.5)')
    p.add_argument('--per_frame', action='store_true',
                   help='Show first 3 individual range-Doppler frames')
    p.add_argument('--save',      type=str, default=None,
                   help='Save figure to this file path (e.g. figures/heatmap.png)')
    p.add_argument('--alpha',     type=float, default=None,
                   help='MTI filter coefficient (0–1). Default: auto-detect from gesture name.')
    return p.parse_args()


if __name__ == '__main__':
    import re
    args = parse_args()

    if args.npy:
        adc_data, chirp_dict = load_npy(args.npy, args.config)
        title = os.path.basename(args.npy)
        gesture_stem = re.sub(r'_rep\d+$', '', os.path.splitext(title)[0], flags=re.IGNORECASE)
    else:
        adc_data, chirp_dict = load_bin(args.label, args.exp_name, args.config)
        title = f'{args.label} — {args.exp_name}'
        gesture_stem = re.sub(r'_rep\d+$', '', args.exp_name, flags=re.IGNORECASE)

    alpha = args.alpha if args.alpha is not None else get_mti_alpha(gesture_stem)
    print(f'MTI alpha = {alpha}  (gesture: {gesture_stem})')

    plot_heatmaps(
        adc_data, chirp_dict,
        title=title,
        max_range=args.max_range,
        show_per_frame=args.per_frame,
        save_path=args.save,
        alpha=alpha,
    )
