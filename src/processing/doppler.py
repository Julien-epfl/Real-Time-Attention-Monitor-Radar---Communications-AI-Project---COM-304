import numpy as np


# Gestures where the subject is the static target — MTI must be gentle.
_STATIC_GESTURES = {"sitting_still"}
# Gestures with slow / intermittent movement.
_SLOW_GESTURES   = {"writing", "phone"}


def get_mti_alpha(gesture_name: str) -> float:
    """
    Return the appropriate MTI filter coefficient for a given gesture.

    Parameters
    ----------
    gesture_name : str
        Gesture stem (e.g. 'sitting_still', 'hand_raising').  The string is
        matched case-insensitively and may contain a repetition suffix such as
        '_rep01'.

    Returns
    -------
    alpha : float
        0.2 for static gestures, 0.6 for slow gestures, 0.8 for active gestures.
    """
    name = gesture_name.lower()
    if any(g in name for g in _STATIC_GESTURES):
        return 0.2
    if any(g in name for g in _SLOW_GESTURES):
        return 0.6
    return 0.8


def doppler_fft(range_fft_data):
    """
    Computes the Doppler FFT on range-FFT output to produce a range-Doppler map.

    Parameters
    ----------
    range_fft_data : np.ndarray
        Shape: (frames, chirps, rx, range_bins)

    Returns
    -------
    rd_map : np.ndarray
        Range-Doppler power map, shape: (frames, doppler_bins, range_bins)
        Averaged across RX antennas, Doppler zero-centered.
    """
    # FFT along chirp (slow-time) axis
    doppler = np.fft.fft(range_fft_data, axis=1)

    # zero-center Doppler
    doppler = np.fft.fftshift(doppler, axes=1)

    # average power across RX channels
    rd_map = np.mean(np.abs(doppler) ** 2, axis=2)

    return rd_map


def mti_filter(range_fft_data, alpha=0.8):
    """
    Moving Target Indicator (MTI) IIR filter for static clutter removal.
    Applies a recursive high-pass filter along the frame axis.

    Parameters
    ----------
    range_fft_data : np.ndarray
        Shape: (frames, chirps, rx, range_bins)
    alpha : float
        Filter coefficient. Higher = more clutter suppression. Default 0.8.

    Returns
    -------
    filtered : np.ndarray
        Clutter-suppressed data, same shape as input.
    """
    filtered = np.zeros_like(range_fft_data)
    filtered[0] = range_fft_data[0]
    for i in range(1, range_fft_data.shape[0]):
        filtered[i] = range_fft_data[i] - alpha * range_fft_data[i - 1] + alpha * filtered[i - 1]
    return filtered
