"""
Digital Beamforming Visualization
===================================
Uses the 4-RX uniform linear array (λ/2 spacing) to compute a
conventional delay-and-sum beamformed Range-Angle map.

Plots:
  1. Range–Angle 2D heatmap  (averaged over all frames, polar & Cartesian)
  2. 3D surface of Range-Angle-Power (optional, toggle with --no3d)

Beamforming math
----------------
  For a ULA with N=4 RX, inter-element spacing d = λ/2:
    steering vector  a(θ) = [e^{j·2π·(d/λ)·n·sin θ}]  for n=0..N-1
    beamformed power  P(r, θ) = |a(θ)^H · x(r)|²
  Scanning θ from -90° to +90° gives spatial angle resolution ≈ 28° for N=4.
  With virtual aperture (TX × RX = 3×4=12), resolution improves to ~8°.

Usage:
    python src/visualization/plot_beamform.py \
        --config scripts/1843_config_lowres \
        --exp_name sitting_still_rep01 \
        --label attentive

    python src/visualization/plot_beamform.py --npy data/attentive/sitting_still_rep01.npy
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.processing.range_fft import rangefft
from src.processing.doppler import mti_filter, get_mti_alpha


# ──────────────────────────────────────────────────────────────────────────────
# Data loader (shared pattern with other scripts)
# ──────────────────────────────────────────────────────────────────────────────

def load_data(args):
    if args.npy:
        import utils.utility as utility
        chirp_dict = utility.read_radar_params(args.config + '.lua')
        return np.load(args.npy), chirp_dict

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
# Beamforming
# ──────────────────────────────────────────────────────────────────────────────

def delay_and_sum_beamform(fft_data, num_angle_bins=181, use_virtual=False):
    """
    Conventional (Bartlett) beamformer on the RX dimension.

    Parameters
    ----------
    fft_data      : (frames, chirps, rx, range_bins)
    num_angle_bins: number of θ points from -90° to +90°
    use_virtual   : if True, also unfold TX dimension for virtual aperture

    Returns
    -------
    bf_map   : (frames, range_bins, num_angle_bins)  power map
    angles   : (num_angle_bins,)  degrees
    """
    frames, chirps, num_rx, range_bins = fft_data.shape

    # Use first chirp for angle estimation (or average over chirps)
    # shape → (frames, rx, range_bins)
    signal = fft_data[:, 0, :, :]

    angles_deg = np.linspace(-90, 90, num_angle_bins)
    angles_rad = np.deg2rad(angles_deg)

    # Steering matrix: (num_rx, num_angle_bins)
    # d/λ = 0.5 for standard λ/2 spacing
    n = np.arange(num_rx)[:, np.newaxis]           # (rx, 1)
    steering = np.exp(1j * np.pi * n * np.sin(angles_rad)[np.newaxis, :])  # (rx, A)

    # Beamform: for each frame and range bin, apply steering vectors
    # signal: (F, RX, R)  steering: (RX, A)
    # output: (F, R, A)
    bf = np.tensordot(signal, np.conj(steering), axes=([1], [0]))   # (F, R, A)
    bf_map = np.abs(bf) ** 2

    return bf_map, angles_deg


# ──────────────────────────────────────────────────────────────────────────────
# Main plot
# ──────────────────────────────────────────────────────────────────────────────

def plot_beamform(adc_data, chirp_dict, title='', max_range=2.0,
                  num_angle_bins=181, show_3d=True, save_path=None, alpha=None):
    """
    Parameters
    ----------
    adc_data   : (frames, chirps, rx, adc_samples)
    chirp_dict : dict from read_radar_params
    alpha      : float | None  MTI coefficient; None = auto-detect from title
    """
    range_res = chirp_dict['range_res']

    if alpha is None:
        alpha = 0.8

    # ── Processing ────────────────────────────────────────────────────────────
    fft_data = rangefft(adc_data)          # (F, C, RX, R)
    fft_data = mti_filter(fft_data, alpha=alpha)

    bf_map, angles = delay_and_sum_beamform(fft_data, num_angle_bins=num_angle_bins)
    # bf_map: (frames, range_bins, angles)

    # Truncate to max_range
    max_bin   = int(max_range / range_res)
    bf_map    = bf_map[:, :max_bin, :]
    ranges    = np.arange(max_bin) * range_res

    # Average over frames → (R, A)
    mean_map  = np.mean(bf_map, axis=0)
    mean_db   = 10 * np.log10(mean_map + 1e-10)

    # ── Figure ────────────────────────────────────────────────────────────────
    ncols = 3 if show_3d else 2
    fig   = plt.figure(figsize=(6 * ncols, 6))
    fig.suptitle(f'Digital Beamforming  {title}', fontsize=13, fontweight='bold')

    # ── Panel 1: Cartesian Range–Angle heatmap ────────────────────────────────
    ax1 = fig.add_subplot(1, ncols, 1)
    im1 = ax1.imshow(
        mean_db,                        # (R, A)
        aspect='auto',
        origin='lower',
        extent=[angles[0], angles[-1], ranges[0], ranges[-1]],
        cmap='jet',
    )
    fig.colorbar(im1, ax=ax1, label='Power (dB)')
    ax1.set_xlabel('Angle (°)')
    ax1.set_ylabel('Range (m)')
    ax1.set_title('Range–Angle Map (Cartesian)')
    ax1.axvline(0, color='white', linewidth=0.7, linestyle='--', alpha=0.6)

    # ── Panel 2: Polar Range–Angle heatmap ───────────────────────────────────
    ax2 = fig.add_subplot(1, ncols, 2, projection='polar')

    # Convert to x/y for polar pcolormesh
    A, R = np.meshgrid(np.deg2rad(angles), ranges)
    power_norm = (mean_db - mean_db.min()) / (mean_db.max() - mean_db.min() + 1e-8)
    pc = ax2.pcolormesh(A, R, power_norm, cmap='jet', shading='gouraud')
    fig.colorbar(pc, ax=ax2, label='Norm. Power')
    ax2.set_theta_zero_location('N')      # 0° at top (boresight)
    ax2.set_theta_direction(-1)           # clockwise
    ax2.set_thetamin(-90)
    ax2.set_thetamax(90)
    ax2.set_title('Range–Angle Map (Polar)', pad=15)

    # ── Panel 3: 3D surface ───────────────────────────────────────────────────
    if show_3d:
        ax3 = fig.add_subplot(1, ncols, 3, projection='3d')
        Agrid, Rgrid = np.meshgrid(angles, ranges)
        ax3.plot_surface(Agrid, Rgrid, mean_db, cmap='viridis',
                         linewidth=0, antialiased=False, alpha=0.9)
        ax3.set_xlabel('Angle (°)')
        ax3.set_ylabel('Range (m)')
        ax3.set_zlabel('Power (dB)')
        ax3.set_title('3D Range–Angle Surface')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',      type=str, default='scripts/1843_config_lowres')
    p.add_argument('--exp_name',    type=str, default='sitting_still_rep01')
    p.add_argument('--label',       type=str, default='attentive')
    p.add_argument('--npy',         type=str, default=None)
    p.add_argument('--max_range',   type=float, default=2.0)
    p.add_argument('--angle_bins',  type=int, default=181)
    p.add_argument('--no3d',        action='store_true', help='Skip 3D surface panel')
    p.add_argument('--save',        type=str, default=None)
    return p.parse_args()


if __name__ == '__main__':
    import re
    args = parse_args()
    adc_data, chirp_dict = load_data(args)
    label = args.npy or f'{args.label}/{args.exp_name}'
    gesture_stem = re.sub(r'_rep\d+$', '', args.exp_name, flags=re.IGNORECASE)
    alpha = get_mti_alpha(gesture_stem)
    print(f'MTI alpha = {alpha}  (gesture: {gesture_stem})')
    plot_beamform(adc_data, chirp_dict, title=label,
                  max_range=args.max_range, num_angle_bins=args.angle_bins,
                  show_3d=not args.no3d, save_path=args.save, alpha=alpha)
