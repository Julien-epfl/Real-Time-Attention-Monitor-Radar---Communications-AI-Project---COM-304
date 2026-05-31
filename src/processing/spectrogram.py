import numpy as np
from scipy.signal import stft
import matplotlib.pyplot as plt


def compute_spectrogram(phase, fs, nperseg=32, noverlap=None, nfft=64):
    """
    Computes the STFT spectrogram of a phase signal.

    Parameters
    ----------
    phase : np.ndarray
        1D unwrapped phase signal, shape: (frames,)
    fs : float
        Sampling frequency in Hz (= 1 / frame_periodicity_s)
    nperseg : int
        STFT window length in samples.
    noverlap : int, optional
        Overlap between windows. Defaults to nperseg // 2.
    nfft : int
        FFT size (zero-pad to this length for frequency resolution).

    Returns
    -------
    f : np.ndarray
        Frequency axis in Hz.
    t : np.ndarray
        Time axis in seconds.
    Sxx : np.ndarray
        Power spectrogram (|STFT|^2), shape: (freq_bins, time_bins)
    """
    if noverlap is None:
        noverlap = nperseg // 2

    f, t, Zxx = stft(phase, fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    Sxx = np.abs(Zxx) ** 2
    return f, t, Sxx


def plot_spectrogram(f, t, Sxx, title='Spectrogram', save_path=None):
    plt.figure(figsize=(8, 4))
    plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading='gouraud', cmap='inferno')
    plt.colorbar(label='Power (dB)')
    plt.ylabel('Frequency (Hz)')
    plt.xlabel('Time (s)')
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
