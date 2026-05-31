import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import utils.save_adc_data as sd
import utils.utility as utility
from utils.singlechip_raw_data_reader_example import TI_PROCESSOR
import matplotlib.pyplot as plt
import argparse

current_dir = os.getcwd()

# ----------------------------------------------------------------------------------------- #
#                                     Processing functions                                  #
# ----------------------------------------------------------------------------------------- #

def rangefft(raw_data):
    """
    Performs a range FFT on the raw data.

    Parameters
    ----------
    raw_data : np.ndarray
        Shape: (frames, chirps, rx, adc_samples)

    Returns
    -------
    fft_data : np.ndarray
        Same shape as input.
    """
    return np.fft.fft(raw_data, axis=-1)


def compute_snr(fft_data):
    power = abs(np.squeeze(np.sum(fft_data, axis=(0, 2, 1)))) ** 2
    peak_idx = np.argmax(power)
    noise = np.delete(power, peak_idx)
    return 10 * np.log10(power[peak_idx] / np.mean(noise))


def plot_rangefft(fft_data, range_res, title='Range FFT', max_range=2.0):
    power = abs(np.squeeze(np.sum(fft_data, axis=(0, 2, 1)))) ** 2
    ranges = np.arange(fft_data.shape[-1]) * range_res

    # limit to max_range to ignore back wall
    max_bin = int(max_range / range_res)
    power = power[:max_bin]
    ranges = ranges[:max_bin]

    plt.plot(ranges, power)
    plt.xlabel('Distance (m)')
    plt.ylabel('Power')
    plt.title(title)
    plt.grid(True)
    plt.show(block=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    type=str, default='scripts/1843_config_lowres', help="Lua config (without .lua)")
    parser.add_argument("--exp_name",  type=str, default='test', help="Capture name (e.g. sitting_still_rep01)")
    parser.add_argument("--label",     type=str, default='attentive', help="Label folder (attentive/distracted/active)")
    parser.add_argument("--max_range", type=float, default=2.0, help="Max range to display in meters (default 2.0)")
    return parser.parse_args()


# ----------------------------------------------------------------------------------------- #
#                                        Main function                                      #
# ----------------------------------------------------------------------------------------- #

def main(args):
    exp_path = os.path.join(current_dir, 'data', args.label)
    json_filename = os.path.join(current_dir, 'scripts')

    chirp_dict = utility.read_radar_params(args.config + '.lua')
    print(f"Range resolution: {chirp_dict['range_res']:.4f} m")

    processor = TI_PROCESSOR()
    mmwave_dict, setup_dict, _, _ = sd.process_json_files(json_filename, chirp_dict, exp_path, args.exp_name)

    adc_data = processor.rawDataReader(setup_dict, mmwave_dict, os.path.join(exp_path, args.exp_name), 'tmp_rdc.mat')
    adc_data = np.stack(adc_data, axis=-1)
    adc_data = np.reshape(adc_data, (adc_data.shape[0], adc_data.shape[1], adc_data.shape[2], adc_data.shape[3]))

    print("Frames: %d | TX: %d | RX: %d | ADC samples: %d" % adc_data.shape)

    fft_data = rangefft(adc_data)
    print(f"SNR: {compute_snr(fft_data):.2f} dB")
    plot_rangefft(fft_data, chirp_dict['range_res'], title=args.exp_name, max_range=args.max_range)


if __name__ == "__main__":
    args = parse_args()
    main(args)
