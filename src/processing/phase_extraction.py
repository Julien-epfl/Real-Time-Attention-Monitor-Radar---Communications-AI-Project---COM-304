import numpy as np


def extract_phase(range_fft_data, range_bin=None):
    """
    Extracts the slow-time phase signal from the range bin with the highest energy.
    This phase signal encodes micro-motion (breathing, fidgeting, etc.).

    Parameters
    ----------
    range_fft_data : np.ndarray
        Shape: (frames, chirps, rx, range_bins)
    range_bin : int, optional
        Which range bin to extract phase from. If None, uses the peak-energy bin.

    Returns
    -------
    phase : np.ndarray
        Unwrapped phase signal, shape: (frames,)
    range_bin : int
        The range bin used.
    """
    # sum across chirps and RX to find peak range bin
    power = np.mean(np.abs(range_fft_data) ** 2, axis=(1, 2))  # (frames, range_bins)
    if range_bin is None:
        range_bin = int(np.argmax(np.mean(power, axis=0)))

    # take first RX, first chirp as the slow-time signal across frames
    slow_time = range_fft_data[:, 0, 0, range_bin]  # (frames,)

    phase = np.unwrap(np.angle(slow_time))
    return phase, range_bin
