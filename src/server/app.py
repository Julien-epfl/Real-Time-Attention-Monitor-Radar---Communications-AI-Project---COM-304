"""
FastAPI WebSocket server for the radar attention monitor.
Pushes JSON to all connected browser clients at 30 FPS.
Signal processing and KNN classification run in a background thread.
"""

import os
import sys
import time
import json
import base64
import threading
import pickle
import numpy as np
from collections import deque
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, _ROOT)

from src.processing.range_fft import rangefft
from src.processing.doppler import mti_filter, doppler_fft
from src.visualization.plot_beamform import delay_and_sum_beamform

# ── Constants ─────────────────────────────────────────────────────────────────
WINDOW_FRAMES = 25       # must equal NUM_FRAMES in lua config and BATCH_FRAMES in live_stream.py
# Classify every PRED_STEP frames on the latest WINDOW_FRAMES (sliding window).
# Lower → more frequent predictions but more CPU. WINDOW_FRAMES = non-overlapping.
PRED_STEP     = 25      # ← TUNE: try 1, 3, 5, 10, 25
# Majority-vote over the last SMOOTH_N predictions before displaying.
# Higher → stabler label but slower reaction. 1 = no smoothing.
SMOOTH_N      = 3       # ← TUNE: try 1, 3, 5, 7
# Only update the displayed label if KNN confidence >= this threshold.
# 0.0 = always update; 0.34 = need >1/3 of k votes; 0.67 = need >2/3.
CONF_THRESHOLD = 0.0     # ← TUNE: try 0.0, 0.34, 0.67
# Override k after loading (None = keep model default).
# k=1 avoids voting deadlock when subtle classes are equidistant.
KNN_K_OVERRIDE = 1       # ← TUNE: try 1, 3, 5
MAX_RANGE_M   = 2.0
N_HIST        = 100   # scrolling time steps
N_RANGE       = 64    # range bins shown in all panels
N_DOPPLER     = 64    # Doppler bins
N_ANGLE       = 181   # angle bins for beamform (-90° … +90°)
TIMELINE_LEN  = 24
DB_RANGE      = 40.0  # dB of dynamic range shown in heatmaps

# Fine-grained gesture labels (order must match training)
FINE_LABELS = [
    'Sitting still', 'Writting', 'Hand rising',
    'Stading up', 'Head nodding', 'Phone',
]
# Clean display names (fixes the typos in training labels)
LABEL_DISPLAY = {
    # Fine-grained labels (SEVEN_CLASS=True in knn_test.py)
    'Sitting still': 'SITTING STILL',
    'Writting':      'WRITING',
    'Hand rising':   'HAND RISING',
    'Stading up':    'STANDING UP',
    'Head nodding':  'HEAD NODDING',
    'Phone':         'PHONE',
    # 3-class coarse labels (SEVEN_CLASS=False in knn_test.py)
    'attentive':     'ATTENTIVE',
    'distracted':    'DISTRACTED',
    'active':        'ACTIVE',
}

CHIRP_DEFAULTS = {
    'num_tx': 3, 'num_rx': 4,
    'samples_per_chirp': 128, 'periodicity': 20.0,
    'chirp_loops': 1, 'sample_rate': 5000000,
}


# ── Server-side colormap LUTs (256×3 uint8) ───────────────────────────────────
def _make_lut(keycolors):
    keys  = np.array(keycolors)
    t_out = np.linspace(0, 1, 256)
    rgb   = np.stack([np.interp(t_out, keys[:, 0], keys[:, i])
                      for i in (1, 2, 3)], axis=1)
    return (rgb * 255).clip(0, 255).astype(np.uint8)

_LUT_VIRIDIS = _make_lut([
    (0.00, 0.267, 0.005, 0.329),
    (0.25, 0.190, 0.407, 0.556),
    (0.50, 0.129, 0.563, 0.551),
    (0.75, 0.369, 0.789, 0.383),
    (1.00, 0.993, 0.906, 0.144),
])
_LUT_PLASMA = _make_lut([
    (0.00, 0.050, 0.030, 0.528),
    (0.25, 0.494, 0.012, 0.658),
    (0.50, 0.799, 0.278, 0.469),
    (0.75, 0.973, 0.585, 0.254),
    (1.00, 0.940, 0.975, 0.131),
])
_LUT_INFERNO = _make_lut([
    (0.00, 0.000, 0.000, 0.016),
    (0.25, 0.341, 0.063, 0.432),
    (0.50, 0.735, 0.215, 0.330),
    (0.75, 0.978, 0.557, 0.035),
    (1.00, 0.988, 1.000, 0.644),
])


def _arr_to_rgb_b64(arr_norm, lut, flip_y=False):
    """Apply colormap LUT to a normalized [0,1] array; return base64-encoded RGB bytes."""
    idx = (np.clip(arr_norm, 0.0, 1.0) * 255).astype(np.uint8)
    rgb = lut[idx]
    if flip_y:
        rgb = rgb[::-1]
    return base64.b64encode(rgb.tobytes()).decode('ascii')


# ── Shared state ──────────────────────────────────────────────────────────────
class PredictionState:
    def __init__(self):
        self._lock          = threading.Lock()
        self.label          = '--'
        self.confidence     = 0.0
        self.probs          = [1/6] * 6   # one per FINE_LABELS
        self.peak_range_m   = 0.0
        self.peak_range_bin = 0
        self.fps            = 0.0
        self.frame_count    = 0
        self.queue_size     = 0
        self.t_start        = time.time()
        self.chirp_dict     = dict(CHIRP_DEFAULTS)
        # heatmap buffers: (rows=range/doppler, cols=time/angle)
        self.ra_map         = np.zeros((N_RANGE, N_ANGLE))
        self.range_hist     = np.zeros((N_RANGE, N_HIST))
        self.doppler_hist   = np.zeros((N_DOPPLER, N_HIST))
        # timeline: newest appended to right
        self.timeline       = deque(maxlen=TIMELINE_LEN)
        self._cached_json   = '{}'
        self._rebuild_json_locked()

    def _rebuild_json_locked(self):
        tl = list(self.timeline)
        while len(tl) < TIMELINE_LEN:
            tl.insert(0, {'state': '', 'confidence': 0.0, 'filled': False})
        self._cached_json = json.dumps({
            'label':            self.label,
            'confidence':       round(self.confidence, 3),
            'probs':            self.probs,
            'peak_range_m':     round(self.peak_range_m, 3),
            'peak_range_bin':   self.peak_range_bin,
            'frame':            self.frame_count,
            'fps':              round(self.fps, 1),
            'uptime':           round(time.time() - self.t_start, 1),
            'queue_size':       self.queue_size,
            'ra_map_b64':       _arr_to_rgb_b64(self.ra_map,       _LUT_INFERNO, flip_y=True),
            'range_hist_b64':   _arr_to_rgb_b64(self.range_hist,   _LUT_VIRIDIS, flip_y=True),
            'doppler_hist_b64': _arr_to_rgb_b64(self.doppler_hist, _LUT_PLASMA,  flip_y=False),
            'timeline':         tl,
            'chirp_dict':       self.chirp_dict,
        })

    def update(self, **kwargs):
        with self._lock:
            for k, v in kwargs.items():
                setattr(self, k, v)
            self._rebuild_json_locked()

    def to_json(self):
        return self._cached_json

    def health(self):
        with self._lock:
            return {
                'status':  'ok',
                'frames':  self.frame_count,
                'clients': len(_clients),
                'fps':     round(self.fps, 1),
                'uptime':  round(time.time() - self.t_start, 1),
            }


state = PredictionState()
_clients: set = set()


# ── KNN loader ────────────────────────────────────────────────────────────────
def load_model_with_pca(model_path, vectors_path, labels_path, n_pca=50):
    """
    Load the KNNClassifier model saved by src/knn_test.py.

    knn_test.py stores the model with 'from ml.KNN import KNNClassifier',
    so we add src/ to sys.path before unpickling so Python can resolve
    the 'ml.KNN' module.  The vectors_path / labels_path / n_pca arguments
    are kept for interface compatibility but are unused.
    """
    if not os.path.exists(model_path):
        return None, None, None, None, None

    # Ensure src/ is on the path so pickle can resolve ml.KNN.KNNClassifier
    _src = os.path.join(_ROOT, 'src')
    if _src not in sys.path:
        sys.path.insert(0, _src)

    try:
        with open(model_path, 'rb') as f:
            knn = pickle.load(f)

        if KNN_K_OVERRIDE is not None:
            knn.k = KNN_K_OVERRIDE
        n_train = len(knn.labels)
        n_feat  = knn.points.shape[1] if knn.points.ndim > 1 else len(knn.points[0])
        print(f'[server] KNN loaded: k={knn.k}, {n_feat}-D float32 features, '
              f'{n_train} training samples')
        # ── Training-data reference stats (compare to [diag] output live) ──
        # Feature layout: [mean_0..mean_127 | std_0..std_127] all L2-normalised
        # Peak range bin in training mean-features (before normalisation)
        half = n_feat // 2
        mean_feats = knn.points[:, :half]      # (n_train, 128) normalised means
        # Un-normalise to recover relative magnitudes per label
        for lbl in sorted(set(knn.labels.tolist())):
            mask = knn.labels == lbl
            avg_mean = mean_feats[mask].mean(axis=0)
            peak = int(np.argmax(avg_mean[4:])) + 4
            print(f'[server]   {lbl:<15} training peak_bin ~{peak}')
        return knn, None, None, None, False
    except Exception as e:
        print(f'[server] Failed to load model ({e}), labels will be blank.')
        return None, None, None, None, False


# ── Signal processing + classification thread ─────────────────────────────────
def processing_loop(frame_queue, knn, pca_params, enable_plots=True, chirp_dict=None):
    _ = pca_params  # reserved for future projection support; KNN uses raw complex vectors

    buf          = deque(maxlen=WINDOW_FRAMES)
    vote_buf     = deque(maxlen=SMOOTH_N)   # last N raw string predictions for smoothing
    frame_count  = 0
    cap_fps      = 0.0
    pred_fps     = 0.0
    fps_t        = time.time()
    fps_n        = 0
    pred_t       = time.time()
    pred_n       = 0
    last_tl_time = time.time()

    if chirp_dict:
        state.update(chirp_dict=chirp_dict)
        adc_samples = int(chirp_dict.get('samples_per_chirp', 128))
    else:
        adc_samples = 128
    range_res = MAX_RANGE_M / adc_samples
    max_bin   = adc_samples   # keep all range bins up to MAX_RANGE_M

    while True:
        try:
            # get one frame at a time so MTI filter sees consecutive frames
            try:
                frame = frame_queue.get(timeout=0.01)
            except Exception:
                continue

            buf.append(frame)
            frame_count += 1
            fps_n += 1

            now = time.time()
            if now - fps_t >= 0.5:
                cap_fps = fps_n / (now - fps_t)
                fps_n   = 0
                fps_t   = now

            if frame_count % 50 == 0:
                print(f'[server] Frame {frame_count} processed, '
                      f'label={state.label}, fps={cap_fps:.1f}')

            # ── signal processing ─────────────────────────────────────────────
            if enable_plots and len(buf) >= 2:
                adc = np.stack(list(buf)[-2:], axis=0)
                rng = rangefft(adc)
                rng = mti_filter(rng)
                cur = rng[1:2]   # (1, chirps, rx, range_bins)

                # range profile — power then dB normalize
                rp     = np.mean(np.abs(cur[0]) ** 2, axis=(0, 1))
                max_b  = min(max_bin, rp.shape[0])
                rp_col = rp[:max_b]
                n_rng  = rp_col.shape[0]
                if n_rng >= N_RANGE:
                    factor = max(1, n_rng // N_RANGE)
                    rp_ds  = rp_col[:factor * N_RANGE].reshape(N_RANGE, factor).mean(1)
                else:
                    rp_ds = np.interp(np.linspace(0, n_rng - 1, N_RANGE),
                                      np.arange(n_rng), rp_col)
                rp_db   = 10.0 * np.log10(rp_ds + 1e-10)
                rp_norm = np.clip((rp_db - rp_db.max() + DB_RANGE) / DB_RANGE, 0.0, 1.0)

                peak_range_bin = int(np.argmax(rp_col))
                peak_range_m   = peak_range_bin * range_res

                # Doppler — amplitude → power → dB normalize
                rd    = doppler_fft(rng[1:2])
                dc    = np.abs(rd[0, :, min(peak_range_bin, rd.shape[2] - 1)])
                n_dop = dc.shape[0]
                if n_dop >= N_DOPPLER:
                    f2    = max(1, n_dop // N_DOPPLER)
                    dc_ds = dc[:f2 * N_DOPPLER].reshape(N_DOPPLER, f2).mean(1)
                else:
                    dc_ds = np.interp(np.linspace(0, n_dop - 1, N_DOPPLER),
                                      np.arange(n_dop), dc)
                dc_db   = 10.0 * np.log10(dc_ds ** 2 + 1e-10)
                dc_norm = np.clip((dc_db - dc_db.max() + DB_RANGE) / DB_RANGE, 0.0, 1.0)

                # beamform (N_RANGE × N_ANGLE), every 5 frames to save CPU
                bf_map = None
                if frame_count % 5 == 0:
                    try:
                        bf, _ = delay_and_sum_beamform(cur, num_angle_bins=N_ANGLE)
                        bf_f  = bf[0, :max_b, :]
                        f3    = max(1, max_b // N_RANGE)
                        bf_ds = bf_f[:f3 * N_RANGE].reshape(N_RANGE, f3, N_ANGLE).mean(1)
                        bf_db  = 10.0 * np.log10(np.abs(bf_ds) ** 2 + 1e-10)
                        bf_map = np.clip((bf_db - bf_db.max() + DB_RANGE) / DB_RANGE, 0.0, 1.0)
                    except Exception as e:
                        print(f'[server] beamform error: {e}')

                with state._lock:
                    state.range_hist   = np.roll(state.range_hist,  -1, axis=1)
                    state.range_hist[:, -1]   = rp_norm
                    state.doppler_hist = np.roll(state.doppler_hist, -1, axis=1)
                    state.doppler_hist[:, -1] = dc_norm
                    if bf_map is not None:
                        state.ra_map = bf_map
                    state.peak_range_m   = peak_range_m
                    state.peak_range_bin = peak_range_bin
                    state.fps            = cap_fps
                    state.frame_count    = frame_count
                    state.queue_size     = frame_queue.qsize()
                    state._rebuild_json_locked()
            else:
                state.update(fps=cap_fps, frame_count=frame_count,
                             queue_size=frame_queue.qsize())

            # ── KNN classification every PRED_STEP frames on latest WINDOW_FRAMES ──
            if (frame_count % PRED_STEP == 0
                    and len(buf) == WINDOW_FRAMES
                    and knn is not None):
                try:
                    frames = np.stack(list(buf), axis=0)   # (WINDOW_FRAMES, chirps, rx, samples)

                    # ── Exact match of knn_test.py _rd_feature() ──
                    # Range FFT → mean+std power profile → 256-D + L2-norm
                    _rng  = np.fft.fft(frames, axis=-1)                        # (F, chirps, rx, bins)
                    _pwr  = np.mean(np.abs(_rng) ** 2, axis=(1, 2))            # (F, bins) real
                    _mean = np.mean(_pwr, axis=0)                               # (128,)

                    # ── No-target guard ──────────────────────────────────────
                    # If peak power (bins 4..64, i.e. ~6cm..1m) is near noise
                    # floor, nobody is in front of the radar — skip classification.
                    _peak_power = float(_mean[4:64].max())
                    _noise_floor = float(_mean[4:64].mean())
                    if _peak_power < _noise_floor * 3.0:
                        state.update(label='--', confidence=0.0,
                                     fps=cap_fps, frame_count=frame_count)
                        continue
                    _std  = np.std(_pwr,  axis=0)                                   # (128,)
                    _vel  = np.mean(np.abs(np.diff(_pwr, axis=0)), axis=0)         # (128,) frame velocity
                    vec_input = np.concatenate([_mean, _std, _vel]).astype(np.float32)  # 384-D
                    norm = np.linalg.norm(vec_input)
                    if norm > 0:
                        vec_input /= norm

                    # KNNClassifier.predict() returns a string label directly
                    label_raw  = knn.predict(vec_input)

                    # k-NN distances for confidence and per-label probabilities
                    distances = np.linalg.norm(
                        knn.points - vec_input.reshape(-1).astype(np.float32),
                        axis=1, ord=knn.distanceType)
                    k_idx  = np.argsort(distances)[:knn.k]
                    k_lbls = knn.labels[k_idx]
                    conf   = float(np.sum(k_lbls == label_raw)) / knn.k

                    # ── DIAGNOSTIC (every 10 classifications) ────────────────
                    if pred_n % 10 == 0:
                        peak_live = int(np.argmax(_mean[4:]) + 4)
                        d_near    = float(distances[k_idx[0]])
                        d_all     = np.sort(distances)
                        d_p10     = float(np.percentile(d_all, 10))
                        print(f'[diag] peak_bin={peak_live} '
                              f'nearest_dist={d_near:.4f} '
                              f'p10_dist={d_p10:.4f} '
                              f'k_labels={list(k_lbls)}')

                    # Only push prediction if it clears the confidence threshold
                    if conf >= CONF_THRESHOLD:
                        vote_buf.append(label_raw)

                    # Majority-vote smoothing over the last SMOOTH_N predictions
                    if vote_buf:
                        votes = list(vote_buf)
                        vals, counts = np.unique(votes, return_counts=True)
                        smoothed_raw = vals[np.argmax(counts)]
                        smooth_conf  = float(np.max(counts)) / len(votes)
                    else:
                        smoothed_raw = label_raw
                        smooth_conf  = conf

                    label_disp = LABEL_DISPLAY.get(str(smoothed_raw), str(smoothed_raw).upper())

                    # Map neighbor votes → FINE_LABELS probability slots
                    # Fine labels map 1-to-1; coarse labels split across 2 slots each
                    _COARSE_TO_FINE = {
                        'attentive':  [0, 1],   # Sitting still, Writting
                        'active':     [2, 3],   # Hand rising, Stading up
                        'distracted': [4, 5],   # Head nodding, Phone
                    }
                    probs = [0.0] * len(FINE_LABELS)
                    for bl in k_lbls:
                        bl_str = str(bl)
                        if bl_str in FINE_LABELS:
                            probs[FINE_LABELS.index(bl_str)] += 1.0
                        else:
                            for slot in _COARSE_TO_FINE.get(bl_str, []):
                                probs[slot] += 0.5
                    probs = [p / knn.k for p in probs]

                    pred_n += 1
                    now2 = time.time()
                    if now2 - pred_t >= 2.0:
                        pred_fps = pred_n / (now2 - pred_t)
                        pred_n   = 0
                        pred_t   = now2

                    tl_entry = None
                    if now2 - last_tl_time >= 1.25:
                        tl_entry = {
                            'state':      label_disp,
                            'confidence': round(smooth_conf, 2),
                            'filled':     True,
                        }
                        last_tl_time = now2

                    with state._lock:
                        state.label      = label_disp
                        state.confidence = smooth_conf
                        state.probs      = probs
                        if tl_entry:
                            state.timeline.append(tl_entry)
                        state._rebuild_json_locked()

                except Exception as e:
                    print(f'[server] KNN error: {e}')

        except Exception as e:
            print(f'[server] processing_loop error: {e}')
            time.sleep(0.01)


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

_static_dir = os.path.join(os.path.dirname(__file__), 'static')
app.mount('/static', StaticFiles(directory=_static_dir), name='static')


@app.get('/')
async def index():
    return FileResponse(os.path.join(_static_dir, 'index.html'))


@app.get('/health')
async def health():
    return JSONResponse(state.health())


@app.websocket('/ws')
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    _clients.add(ws)
    try:
        # send latest snapshot immediately so client doesn't wait 33 ms
        await ws.send_text(state.to_json())
        while True:
            try:
                await ws.send_text(state.to_json())
                await asyncio.sleep(1 / 30)
            except Exception as e:
                print(f'[server] WebSocket send error: {e}')
                break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f'[server] WebSocket error: {e}')
    finally:
        _clients.discard(ws)


@app.get('/stats')
async def stats():
    return JSONResponse(state.health())
