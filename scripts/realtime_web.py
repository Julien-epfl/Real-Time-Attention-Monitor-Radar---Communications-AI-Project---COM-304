"""
Web-based real-time radar attention monitor.

Usage:
    python scripts/realtime_web.py --dummy
    python scripts/realtime_web.py
    python scripts/realtime_web.py --port 8765
"""

import os
import sys
import time
import queue
import threading
import argparse
import webbrowser
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _ROOT)

import uvicorn
from src.server.app import (
    app, state,
    processing_loop,
    load_model_with_pca,
    N_RANGE, N_DOPPLER, N_ANGLE, N_HIST, TIMELINE_LEN,
    FINE_LABELS, LABEL_DISPLAY,
)

CHIRP_DICT_DEFAULTS = {
    'num_rx': 4, 'num_tx': 3,
    'samples_per_chirp': 128,   # match 1843_config_lowres: ADC_SAMPLES=128
    'periodicity': 20.0,         # match 1843_config_lowres: PERIODICITY=20 ms
    'chirp_loops': 1,            # match 1843_config_lowres: CHIRP_LOOPS=1
    'sample_rate': 4_500_000,    # match 1843_config_lowres: SAMPLE_RATE=4500 ksps
}

WINDOW_FRAMES = 25   # informational — actual value lives in src/server/app.py

# 8-second cycle: ATTENTIVE → DISTRACTED → ACTIVE
_DUMMY_STATES  = ['ATTENTIVE', 'DISTRACTED', 'ACTIVE']
_DUMMY_CYCLE_S = 8.0


# ── Realistic dummy frame generator ──────────────────────────────────────────
def _make_dummy_frame(chirp_loops, num_rx, n_samples,
                      range_bin, velocity_norm, angle_deg, noise_level):
    """
    Generate one complex ADC frame with a single synthetic target.
    - range_bin:      target range expressed as an FFT bin index
    - velocity_norm:  normalised Doppler phase per chirp [0…1]
    - angle_deg:      target azimuth relative to boresight (-90 … +90)
    - noise_level:    complex Gaussian noise standard deviation

    The target is injected as a complex IF sinusoid at frequency rb/N so
    that after the range FFT (np.fft.fft along the ADC-sample axis) the
    power concentrates at bin `rb`.  A time-domain spike would spread
    energy uniformly across all bins, making the no-target guard in
    processing_loop reject every frame.
    """
    frame = ((np.random.randn(chirp_loops, num_rx, n_samples)
              + 1j * np.random.randn(chirp_loops, num_rx, n_samples))
             * noise_level)

    rb = int(np.clip(range_bin, 4, n_samples // 2 - 1))  # stay inside guard band
    chirp_idx = np.arange(chirp_loops)
    rx_idx    = np.arange(num_rx)

    doppler_phase  = velocity_norm * chirp_idx * 2 * np.pi          # (chirp_loops,)
    spatial_phase  = rx_idx * np.pi * np.sin(np.radians(angle_deg)) # (num_rx,)
    # Per-chirp-per-rx complex amplitude (doppler + spatial steering)
    amplitude = 4.0 * np.exp(
        1j * (doppler_phase[:, None] + spatial_phase[None, :]))      # (chirp_loops, num_rx)

    # Complex sinusoid at range bin `rb` — after FFT this peaks at bin rb
    t          = np.arange(n_samples)                                 # (n_samples,)
    sinusoid   = np.exp(1j * 2 * np.pi * rb * t / n_samples)         # (n_samples,)
    # Broadcast: (chirp_loops, num_rx, 1) * (n_samples,) → (chirp_loops, num_rx, n_samples)
    frame += amplitude[:, :, np.newaxis] * sinusoid[np.newaxis, np.newaxis, :]
    return frame


def dummy_loop(frame_queue, chirp_dict):
    # chirps_per_frame = num_tx * chirp_loops — matches real radar frame shape (3, 4, 128)
    num_tx             = int(chirp_dict.get('num_tx',           3))
    chirp_loops_per_tx = int(chirp_dict.get('chirp_loops',      1))
    chirps_per_frame   = num_tx * chirp_loops_per_tx
    num_rx             = int(chirp_dict.get('num_rx',            4))
    n_samples          = int(chirp_dict.get('samples_per_chirp', 128))
    period             = float(chirp_dict.get('periodicity',    20.0)) / 1000.0  # seconds

    t_start  = time.time()
    frame_no = 0

    while True:
        elapsed    = time.time() - t_start
        state_idx  = int(elapsed / _DUMMY_CYCLE_S) % len(_DUMMY_STATES)
        cur_state  = _DUMMY_STATES[state_idx]
        phase_frac = (elapsed % _DUMMY_CYCLE_S) / _DUMMY_CYCLE_S  # 0 → 1

        # slowly drifting target position
        range_bin = 20 + 20 * np.sin(elapsed * 0.12)
        angle_deg =  0 + 35 * np.sin(elapsed * 0.08)

        if cur_state == 'ATTENTIVE':
            velocity    = 0.02 + 0.01 * np.sin(elapsed * 0.5)  # barely moving
            noise_level = 0.12
        elif cur_state == 'DISTRACTED':
            velocity    = 0.15 + 0.08 * np.sin(elapsed * 1.2)  # head nodding
            noise_level = 0.20
        else:  # ACTIVE
            velocity    = 0.45 + 0.25 * np.sin(elapsed * 2.5)  # hand raising
            noise_level = 0.30

        frame = _make_dummy_frame(
            chirps_per_frame, num_rx, n_samples,
            range_bin, velocity, angle_deg, noise_level)

        # drop stale frames before enqueuing
        while not frame_queue.empty():
            try:
                frame_queue.get_nowait()
            except Exception:
                break
        try:
            frame_queue.put_nowait(frame)
        except Exception:
            pass

        frame_no += 1
        time.sleep(period)


# ── Live radar loop ───────────────────────────────────────────────────────────
def live_loop(frame_queue, chirp_dict, config_path):
    from src.capture.live_stream import LiveFrameProducer
    producer = LiveFrameProducer(frame_queue, chirp_dict, config_path)
    producer.run()


# ── FastAPI server ────────────────────────────────────────────────────────────
def start_server(port):
    import asyncio
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    uvicorn.run(app, host='localhost', port=port, log_level='warning')


# ── Health check helper ───────────────────────────────────────────────────────
def wait_for_server(port, timeout=10.0):
    import urllib.request
    url  = f'http://localhost:{port}/health'
    t0   = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                body = r.read().decode()
                print(f'[web] Server health: {body}')
                return True
        except Exception:
            time.sleep(0.25)
    print('[web] Warning: server health check timed out.')
    return False


# ── Main ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description='Web-based radar attention monitor')
    p.add_argument('--dummy',      action='store_true',
                   help='Synthetic frames, no hardware')
    p.add_argument('--no-browser', action='store_true',
                   help='Do not auto-open browser')
    p.add_argument('--no-plots',   action='store_true',
                   help='Disable heatmap processing')
    p.add_argument('--port',       type=int, default=8765)
    p.add_argument('--config',     type=str, default='scripts/1843_config_lowres')
    p.add_argument('--model',      type=str, default='models/knn_model.pkl')
    p.add_argument('--vectors',    type=str, default='models/knn_train_vectors.npy')
    p.add_argument('--labels',     type=str, default='models/knn_train_labels.npy')
    p.add_argument('--pca-dims',   type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()

    # ── Radar config ──────────────────────────────────────────────────────────
    chirp_dict = dict(CHIRP_DICT_DEFAULTS)
    if not args.dummy:
        try:
            import utils.utility as utility
            chirp_dict = utility.read_radar_params(args.config + '.lua')
            print(f'[web] Loaded config: {args.config}.lua')
        except Exception as e:
            print(f'[web] Config load failed ({e}), using defaults.')

    # ── Model + PCA ───────────────────────────────────────────────────────────
    knn, pca_mean, pca_std, pca_comps, use_pca = load_model_with_pca(
        args.model, args.vectors, args.labels, n_pca=args.pca_dims)
    if knn is not None:
        print(f'[web] KNN model loaded (PCA: {use_pca})')
    else:
        print('[web] No KNN model found — labels will be blank.')

    pca_params = (pca_mean, pca_std, pca_comps, use_pca)

    # ── Frame queue ───────────────────────────────────────────────────────────
    frame_queue = queue.Queue(maxsize=30)

    # ── Threads — radar first, then processing, then server ──────────────────
    if args.dummy:
        radar_t = threading.Thread(
            target=dummy_loop, args=(frame_queue, chirp_dict), daemon=True)
        print('[web] DUMMY mode — no hardware required.')
    else:
        radar_t = threading.Thread(
            target=live_loop,
            args=(frame_queue, chirp_dict, args.config),
            daemon=True)

    proc_t = threading.Thread(
        target=processing_loop,
        args=(frame_queue, knn, pca_params, not args.no_plots, chirp_dict),
        daemon=True)

    server_t = threading.Thread(
        target=start_server, args=(args.port,), daemon=True)

    # start radar capture first so frames are available immediately
    radar_t.start()
    proc_t.start()
    server_t.start()

    url = f'http://localhost:{args.port}'
    print(f'[web] Dashboard -> {url}')
    print('[web] Press Ctrl+C to stop.\n')

    # wait for server to be ready before opening browser
    wait_for_server(args.port, timeout=10.0)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        radar_t.join()
    except KeyboardInterrupt:
        print('\n[web] Stopped.')


if __name__ == '__main__':
    main()
