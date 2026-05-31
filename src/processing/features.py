"""
Shared feature extraction for training and real-time inference.

Both train_simple.py and realtime.py import from here so that training
and inference always compute identical features.

Public API
----------
FEATURE_NAMES : list[str]
extract_features(adc, alpha=0.8) -> np.ndarray shape (8,)
extract_features_from_buffer(buffer, alpha=0.8) -> np.ndarray shape (1, 8)
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.processing.range_fft import rangefft
from src.processing.doppler import mti_filter, doppler_fft
from src.processing.phase_extraction import extract_phase

FEATURE_NAMES = [
    'phase_variance',
    'phase_range',
    'doppler_spread',
    'range_stability',
    'mean_power',
    'doppler_asymmetry',
    'phase_periodicity',
    'spectral_entropy',
]


def extract_features(adc, alpha=0.8):
    """
    Extract 8 motion features from a multi-frame ADC cube.

    Parameters
    ----------
    adc : np.ndarray, shape (frames, chirps, rx, adc_samples)
    alpha : float
        MTI filter coefficient.
        Pass get_mti_alpha(gesture) during training.
        Use the default 0.8 at inference (gesture is unknown).

    Returns
    -------
    np.ndarray, shape (8,), dtype float32
    """
    fft_data = rangefft(adc)
    fft_data = mti_filter(fft_data, alpha=alpha)

    phase, range_bin = extract_phase(fft_data)

    power    = np.mean(np.abs(fft_data) ** 2, axis=(1, 2))  # (frames, range_bins)
    peak_pwr = power[:, range_bin]                           # (frames,)

    rd_map = doppler_fft(fft_data)  # (frames, doppler_bins, range_bins)

    # ── features ──────────────────────────────────────────────────────────────
    phase_variance  = float(np.var(phase))
    phase_range     = float(np.max(phase) - np.min(phase))
    doppler_spread  = float(np.mean(np.std(rd_map, axis=1)))
    range_stability = float(np.std(peak_pwr))
    mean_power      = float(np.mean(peak_pwr))

    n_dop      = rd_map.shape[1]
    mid        = n_dop // 2
    pos_energy = float(np.mean(rd_map[:, mid + 1:, :]))
    neg_energy = float(np.mean(rd_map[:, :mid, :]))
    doppler_asymmetry = abs(pos_energy - neg_energy)

    phase_c = phase - phase.mean()
    denom   = float(np.var(phase_c)) + 1e-8
    phase_periodicity = float(np.mean(phase_c[:-1] * phase_c[1:]) / denom)

    doppler_psd = np.mean(rd_map, axis=(0, 2))
    doppler_psd = doppler_psd / (doppler_psd.sum() + 1e-8)
    spectral_entropy = float(-np.sum(doppler_psd * np.log(doppler_psd + 1e-8)))

    return np.array([
        phase_variance,
        phase_range,
        doppler_spread,
        range_stability,
        mean_power,
        doppler_asymmetry,
        phase_periodicity,
        spectral_entropy,
    ], dtype=np.float32)


def extract_features_from_buffer(buffer, alpha=0.8):
    """
    Extract features from a deque/list of raw ADC frames.

    Parameters
    ----------
    buffer : sequence of np.ndarray, each shape (chirps, rx, adc_samples)
    alpha : float

    Returns
    -------
    np.ndarray, shape (1, 8) -- ready for sklearn predict / transform
    """
    adc = np.stack(list(buffer), axis=0)  # (frames, chirps, rx, adc_samples)
    return extract_features(adc, alpha=alpha).reshape(1, -1)
