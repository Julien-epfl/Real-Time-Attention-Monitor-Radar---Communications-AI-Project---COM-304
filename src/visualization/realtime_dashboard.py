"""
Real-time Radar Attention Monitor dashboard.

Opens a matplotlib popup window showing four live panels:
  01  Range–Angle beamform heatmap   (inferno)
  02  Range–Time power scrolling      (viridis)
  03  Doppler–Time scrolling          (plasma)
  04  Attention State + confidence    (KNN classifier)

Usage (standalone --dummy mode, no hardware required):
    python src/visualization/realtime_dashboard.py --dummy

Integration (pass frames via queue from streaming thread):
    from src.visualization.realtime_dashboard import RealtimeDashboard
    import queue, threading

    frame_queue = queue.Queue(maxsize=10)
    stream_thread = threading.Thread(target=your_streaming_loop,
                                     kwargs={'frame_queue': frame_queue}, daemon=True)
    stream_thread.start()
    RealtimeDashboard(frame_queue, chirp_dict).run()
"""

import os
import sys
import queue
import time
import argparse
import threading
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
# model pickle was saved with class path ml.KNN (from src/), so src/ must be on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.processing.range_fft import rangefft
from src.processing.doppler import mti_filter, doppler_fft
from src.visualization.plot_beamform import delay_and_sum_beamform

# ── 6-class colours (fine gesture labels, FIDGETING excluded) ─────────────────
# Attentive family → greens, Active family → blues, Distracted family → warm
_STATE_COLORS = {
    'SITTING STILL': '#4ade80',   # phosphor green
    'WRITTING':      '#86efac',   # light green  (typo preserved from training)
    'HAND RISING':   '#60a5fa',   # blue
    'STADING UP':    '#93c5fd',   # light blue   (typo preserved from training)
    'HEAD NODDING':  '#fbbf24',   # amber
    'PHONE':         '#fb923c',   # orange
    '--':            '#4e5b6c',   # placeholder before first prediction
}
_STATE_FAMILY = {
    'SITTING STILL': 'ATTENTIVE',
    'WRITTING':      'ATTENTIVE',
    'HAND RISING':   'ACTIVE',
    'STADING UP':    'ACTIVE',
    'HEAD NODDING':  'DISTRACTED',
    'PHONE':         'DISTRACTED',
}
# Display names: corrected spellings for UI; internal keys must match model labels
_STATE_DISPLAY = {
    'WRITTING':   'WRITING',
    'HAND RISING': 'HAND RAISING',
    'STADING UP':  'STANDING UP',
}

# ── Dashboard constants ────────────────────────────────────────────────────────
FPS               = 30          # target animation rate
TICK_MS           = 1000 // FPS
SCROLL_SECONDS    = 5           # seconds of history in scrolling panels
N_ANGLE_BINS      = 181         # -90° to +90°
MAX_RANGE_M       = 2.0
PRED_PERIOD       = 25          # frames between KNN classifications
TIMELINE_SECONDS  = 30          # seconds of prediction timeline
CONF_THRESHOLD    = 0.65        # τ line on confidence bar

CHIRP_DICT_DEFAULTS = {
    'num_rx': 4, 'num_tx': 3,
    'samples_per_chirp': 256,
    'periodicity': 50.0,
    'chirp_loops': 64,
    'sample_rate': 5e6,
    'range_res': MAX_RANGE_M / 64,
}


# ── Optional KNN model ─────────────────────────────────────────────────────────

def _try_load_knn(model_path):
    """Return a fitted KNNClassifier if the path exists, else None."""
    if model_path and os.path.exists(model_path):
        try:
            import pickle
            with open(model_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"[dashboard] Could not load KNN model: {e}")
    return None


# ── Dummy frame generator ──────────────────────────────────────────────────────

class DummyFrameProducer:
    """
    Generates synthetic radar frames to test the dashboard without hardware.
    Cycles through all 6 fine-grained gesture classes.
    """

    def __init__(self, frame_queue: queue.Queue, chirp_dict: dict, fps: float = FPS):
        self._q = frame_queue
        self._cd = chirp_dict
        self._fps = fps
        self._t = 0
        self._state_idx = 0
        self._state_frames = 0
        self._states = [k for k in _STATE_COLORS if k != '--']
        self._state_schedule = [8 * fps] * len(self._states)

        self._shape = (
            int(chirp_dict.get('num_tx', 3)) * int(chirp_dict.get('chirp_loops', 64)),
            int(chirp_dict.get('num_rx', 4)),
            int(chirp_dict.get('samples_per_chirp', 256)),
        )

    def _make_frame(self):
        state = self._states[self._state_idx]
        family = _STATE_FAMILY.get(state, 'ATTENTIVE')
        jitter = {'ATTENTIVE': 0.1, 'DISTRACTED': 0.4, 'ACTIVE': 1.0}[family]
        frame = (np.random.randn(*self._shape) + 1j * np.random.randn(*self._shape)) * jitter
        # inject a synthetic target at a fixed range/angle
        target_range_bin = 20 + self._state_idx * 8
        frame[:, :, target_range_bin] += 3.0 * np.exp(1j * 2 * np.pi * self._t / 30)
        return frame

    def run(self):
        period = 1.0 / self._fps
        while True:
            self._t += 1
            self._state_frames += 1
            if self._state_frames >= self._state_schedule[self._state_idx]:
                self._state_idx = (self._state_idx + 1) % len(self._states)
                self._state_frames = 0

            frame = self._make_frame()
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                pass  # drop frame if consumer is slow

            time.sleep(period)


# ── Main dashboard class ───────────────────────────────────────────────────────

class RealtimeDashboard:
    """
    Matplotlib-based live dashboard for the radar attention monitor.

    Parameters
    ----------
    frame_queue : queue.Queue
        Each item is a raw ADC frame: np.ndarray (chirps, rx, adc_samples).
    chirp_dict  : dict
        Radar config (periodicity, range_res, num_rx, …).
    knn_model   : optional fitted KNNClassifier
        If None the classifier panel shows "--" until a model is provided.
    """

    def __init__(self, frame_queue: queue.Queue, chirp_dict: dict, knn_model=None):
        self._q = frame_queue
        self._cd = {**CHIRP_DICT_DEFAULTS, **chirp_dict}
        self._knn = knn_model

        num_rx     = int(self._cd.get('num_rx', 4))
        num_tx     = int(self._cd.get('num_tx', 3))
        adc_samp   = int(self._cd.get('samples_per_chirp', 256))
        chirp_loop = int(self._cd.get('chirp_loops', 64))
        range_res  = float(self._cd.get('range_res', MAX_RANGE_M / 64))

        self._range_res  = range_res
        self._max_bin    = int(MAX_RANGE_M / range_res)
        self._n_hist     = int(SCROLL_SECONDS * FPS)
        self._n_doppler  = chirp_loop * num_tx  # total chirps per frame = loops × TX
        self._frame_buf  = deque(maxlen=PRED_PERIOD)  # buffer for classification
        self._prev_frame = None

        # Scrolling buffers: (range_bins × n_hist) and (doppler_bins × n_hist)
        self._rt_buf  = np.zeros((self._max_bin, self._n_hist))
        self._dt_buf  = np.zeros((self._n_doppler, self._n_hist))
        self._ra_map  = np.zeros((self._max_bin, N_ANGLE_BINS))
        self._angles  = np.linspace(-90, 90, N_ANGLE_BINS)

        # Pre-compute beamforming steering matrix — reused every frame
        _n = np.arange(num_rx)[:, np.newaxis]
        self._steering_conj = np.conj(
            np.exp(1j * np.pi * _n * np.sin(np.deg2rad(self._angles))[np.newaxis, :])
        )  # (num_rx, N_ANGLE_BINS)

        # Attention state
        self._state      = '--'
        self._confidence = 0.0
        self._peak_range = 0
        n_tl_blocks      = int(TIMELINE_SECONDS * FPS / PRED_PERIOD)
        self._timeline   = [None] * n_tl_blocks  # None = empty, else (state, conf)

        # Frame counter / FPS
        self._frame_count = 0
        self._dropped     = 0
        self._t_start     = time.time()
        self._fps_val     = 0.0
        self._last_fps_t  = time.time()
        self._fps_frames  = 0

        self._build_figure()

        # Background processing thread — keeps signal processing off the GUI thread
        self._disp_q = queue.Queue(maxsize=1)
        threading.Thread(target=self._proc_loop, daemon=True).start()

    # ── Figure construction ────────────────────────────────────────────────────

    def _build_figure(self):
        plt.style.use('dark_background')
        self._fig = plt.figure(figsize=(14, 8), facecolor='#07090b')

        gs = gridspec.GridSpec(2, 2, figure=self._fig,
                               hspace=0.32, wspace=0.28,
                               left=0.06, right=0.97, top=0.91, bottom=0.07)

        panel_fc = '#0d1218'
        tick_kw  = dict(colors='#4e5b6c', labelsize=8)

        # ── Panel 01: Range-Angle ──────────────────────────────────────────────
        ax1 = self._fig.add_subplot(gs[0, 0], facecolor=panel_fc)
        im1 = ax1.imshow(
            self._ra_map, aspect='auto', origin='lower',
            extent=[-90, 90, 0, MAX_RANGE_M],
            cmap='inferno', vmin=0, vmax=1,
        )
        cb1 = self._fig.colorbar(im1, ax=ax1, pad=0.02, fraction=0.046)
        cb1.ax.tick_params(**tick_kw)
        cb1.set_label('Norm. power', color='#4e5b6c', fontsize=7)
        ax1.set_title('01  Range — Angle  ·  Beamform', color='#d8e2ee',
                      fontsize=9, fontweight='bold', loc='left', pad=5)
        ax1.set_xlabel('Angle (°)', color='#4e5b6c', fontsize=8)
        ax1.set_ylabel('Range (m)', color='#4e5b6c', fontsize=8)
        ax1.tick_params(**tick_kw)
        ax1.set_xticks([-90, -45, 0, 45, 90])
        ax1.axvline(0, color='white', linewidth=0.5, linestyle='--', alpha=0.3)
        # Crosshair for peak target
        self._xhair_v = ax1.axvline(0, color='white', lw=0.8, alpha=0.7)
        self._xhair_h = ax1.axhline(1.0, color='white', lw=0.8, alpha=0.7)

        # ── Panel 02: Range-Time ───────────────────────────────────────────────
        ax2 = self._fig.add_subplot(gs[0, 1], facecolor=panel_fc)
        t_axis = np.linspace(-SCROLL_SECONDS, 0, self._n_hist)
        im2 = ax2.imshow(
            self._rt_buf, aspect='auto', origin='lower',
            extent=[t_axis[0], t_axis[-1], 0, MAX_RANGE_M],
            cmap='viridis', vmin=0, vmax=1,
        )
        cb2 = self._fig.colorbar(im2, ax=ax2, pad=0.02, fraction=0.046)
        cb2.ax.tick_params(**tick_kw)
        cb2.set_label('Norm. power', color='#4e5b6c', fontsize=7)
        ax2.set_title('02  Range — Time  ·  Power (5s)', color='#d8e2ee',
                      fontsize=9, fontweight='bold', loc='left', pad=5)
        ax2.set_xlabel('Time (s)', color='#4e5b6c', fontsize=8)
        ax2.set_ylabel('Range (m)', color='#4e5b6c', fontsize=8)
        ax2.tick_params(**tick_kw)
        self._peak_line = ax2.axhline(1.0, color='white', lw=0.8, linestyle='--', alpha=0.7)

        # ── Panel 03: Doppler-Time ─────────────────────────────────────────────
        ax3 = self._fig.add_subplot(gs[1, 0], facecolor=panel_fc)
        fs_doppler = 1.0 / (self._cd['periodicity'] * 1e-3)
        doppler_max = fs_doppler / 2
        im3 = ax3.imshow(
            self._dt_buf, aspect='auto', origin='lower',
            extent=[t_axis[0], t_axis[-1], -doppler_max, doppler_max],
            cmap='plasma', vmin=0, vmax=1,
        )
        cb3 = self._fig.colorbar(im3, ax=ax3, pad=0.02, fraction=0.046)
        cb3.ax.tick_params(**tick_kw)
        cb3.set_label('Norm. power', color='#4e5b6c', fontsize=7)
        ax3.set_title('03  Doppler — Time  ·  ±{:.0f} Hz (5s)'.format(doppler_max),
                      color='#d8e2ee', fontsize=9, fontweight='bold', loc='left', pad=5)
        ax3.set_xlabel('Time (s)', color='#4e5b6c', fontsize=8)
        ax3.set_ylabel('Doppler (Hz)', color='#4e5b6c', fontsize=8)
        ax3.tick_params(**tick_kw)
        ax3.axhline(0, color='white', lw=0.6, linestyle='--', alpha=0.4)

        # ── Panel 04: Attention State ──────────────────────────────────────────
        ax4 = self._fig.add_subplot(gs[1, 1], facecolor=panel_fc)
        ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)
        ax4.axis('off')

        # State label (centred, large)
        self._cls_text = ax4.text(
            0.5, 0.70, '--', transform=ax4.transAxes,
            ha='center', va='center',
            fontsize=18, fontweight='bold', color='#4e5b6c',
            fontfamily='monospace',
        )
        # Sub-label (dwell time)
        self._cls_sub = ax4.text(
            0.5, 0.58, '', transform=ax4.transAxes,
            ha='center', va='center',
            fontsize=8, color='#4e5b6c', fontfamily='monospace',
        )
        # Confidence label
        ax4.text(0.04, 0.50, 'CONFIDENCE', transform=ax4.transAxes,
                 fontsize=7, color='#4e5b6c', fontfamily='monospace')
        self._conf_pct_text = ax4.text(
            0.96, 0.50, '0%', transform=ax4.transAxes,
            ha='right', fontsize=9, fontweight='bold', color='#4e5b6c',
            fontfamily='monospace',
        )
        # Confidence bar background
        from matplotlib.patches import Rectangle
        bar_y, bar_h = 0.44, 0.035
        ax4.add_patch(Rectangle((0.04, bar_y), 0.92, bar_h,
                                 transform=ax4.transAxes,
                                 facecolor='#0a0e13', edgecolor='#1a232e', lw=0.8))
        self._conf_bar = ax4.add_patch(Rectangle((0.04, bar_y), 0, bar_h,
                                                   transform=ax4.transAxes,
                                                   facecolor='#4e5b6c', lw=0))
        # τ threshold line
        tau_x = 0.04 + 0.92 * CONF_THRESHOLD
        ax4.plot([tau_x, tau_x], [bar_y, bar_y + bar_h],
                 transform=ax4.transAxes,
                 color='white', lw=0.8, alpha=0.5)
        ax4.text(tau_x, bar_y + bar_h + 0.015, 'τ', transform=ax4.transAxes,
                 ha='center', fontsize=7, color='#4e5b6c')

        # Timeline header
        n_tl = len(self._timeline)
        ax4.text(0.04, 0.385, 'LAST 30s  ·  PREDICTIONS', transform=ax4.transAxes,
                 fontsize=7, color='#4e5b6c', fontfamily='monospace')
        # Timeline blocks
        block_w  = 0.92 / n_tl
        block_h  = 0.05
        block_y  = 0.31
        self._tl_patches = []
        for i in range(n_tl):
            bx = 0.04 + i * block_w
            rect = ax4.add_patch(Rectangle((bx, block_y), block_w - 0.004, block_h,
                                            transform=ax4.transAxes,
                                            facecolor='#0a0e13',
                                            edgecolor='#1a232e', lw=0.5,
                                            linestyle='--'))
            self._tl_patches.append(rect)

        # Timeline footer
        ax4.text(0.04, block_y - 0.04, '-30s', transform=ax4.transAxes,
                 fontsize=6, color='#4e5b6c', fontfamily='monospace')
        ax4.text(0.35, block_y - 0.04, '-20s', transform=ax4.transAxes,
                 fontsize=6, color='#4e5b6c', fontfamily='monospace')
        ax4.text(0.66, block_y - 0.04, '-10s', transform=ax4.transAxes,
                 fontsize=6, color='#4e5b6c', fontfamily='monospace')
        ax4.text(0.93, block_y - 0.04, 'now', transform=ax4.transAxes,
                 fontsize=6, color='#4e5b6c', fontfamily='monospace', ha='right')

        # Legend
        # Two-row legend for 7 gestures (skip '--' placeholder)
        gesture_items = [(k, v) for k, v in _STATE_COLORS.items() if k != '--']
        row1 = gesture_items[:4]
        row2 = gesture_items[4:]
        for row_idx, row in enumerate([row1, row2]):
            row_y = 0.16 - row_idx * 0.07
            n = len(row)
            for col_idx, (state, col) in enumerate(row):
                lx = 0.04 + col_idx * (0.92 / 4)
                ax4.add_patch(Rectangle((lx, row_y), 0.012, 0.022,
                                         transform=ax4.transAxes,
                                         facecolor=col, lw=0))
                ax4.text(lx + 0.018, row_y + 0.011, _STATE_DISPLAY.get(state, state), transform=ax4.transAxes,
                         fontsize=6, color='#8593a4', fontfamily='monospace', va='center')

        ax4.set_title('04  Attention State  ·  6 gestures', color='#d8e2ee',
                      fontsize=9, fontweight='bold', loc='left', pad=5)
        ax4.text(0.99, 1.02, 'KNN · k=3 · 6-CLASS',
                 transform=ax4.transAxes, ha='right',
                 fontsize=7, color='#4e5b6c', fontfamily='monospace')

        # Store axes / images for updates
        self._ax1, self._ax2, self._ax3, self._ax4 = ax1, ax2, ax3, ax4
        self._im1, self._im2, self._im3 = im1, im2, im3
        self._bar_y, self._bar_h = bar_y, bar_h

        # Suptitle (FPS counter)
        cd = self._cd
        subtitle = (f"COM-405  ·  {cd['num_tx']}T×{cd['num_rx']}R  ·  "
                    f"{cd['samples_per_chirp']} samp  ·  {cd['periodicity']} ms  ·  "
                    f"{cd['sample_rate']/1e6:.2f} MS/s")
        self._suptitle = self._fig.suptitle(
            f"Radar Attention Monitor  |  {subtitle}  |  FPS: 0.0  |  Frame: 0",
            color='#d8e2ee', fontsize=9, y=0.98,
        )

        self._fig.patch.set_facecolor('#07090b')
        self._dwell_t = 0

    # ── Per-frame signal processing ────────────────────────────────────────────

    def _process_frame(self, raw_frame: np.ndarray):
        """
        Process one raw ADC frame through the full signal chain.

        raw_frame : (chirps, rx, adc_samples)
        """
        # Expand to (1, chirps, rx, adc_samples) for shared pipeline functions
        frame4 = raw_frame[np.newaxis]

        if self._prev_frame is not None:
            pair = np.concatenate([self._prev_frame[np.newaxis], frame4], axis=0)
        else:
            pair = np.concatenate([frame4, frame4], axis=0)

        rng = rangefft(pair)
        rng = mti_filter(rng)

        # Current filtered frame
        cur = rng[1:2]  # (1, chirps, rx, range_bins)

        # ── Range-Angle (inline beamform with pre-computed steering matrix) ──────
        signal = cur[0, 0, :, :self._max_bin]                     # (rx, max_bin)
        bf_frame = np.abs(signal.T @ self._steering_conj) ** 2    # (max_bin, N_ANGLE_BINS)
        _mn, _mx = bf_frame.min(), bf_frame.max()
        self._ra_map = (bf_frame - _mn) / (_mx - _mn + 1e-8)

        # Peak target location
        peak_angle_bin = int(np.argmax(np.max(bf_frame, axis=0)))
        peak_range_bin = int(np.argmax(np.max(bf_frame, axis=1)))
        self._peak_angle = self._angles[peak_angle_bin]
        self._peak_range = peak_range_bin * self._range_res

        # ── Range-Time (power profile) ─────────────────────────────────────────
        range_power = np.mean(np.abs(cur[0]) ** 2, axis=(0, 1))[:self._max_bin]
        _mn, _mx = range_power.min(), range_power.max()
        range_col = (range_power - _mn) / (_mx - _mn + 1e-8)
        self._rt_buf = np.roll(self._rt_buf, -1, axis=1)
        self._rt_buf[:, -1] = range_col

        # ── Doppler-Time (Doppler spectrum at peak range bin) ──────────────────
        rd_map = doppler_fft(rng[1:2])  # (1, doppler_bins, range_bins)
        doppler_col = rd_map[0, :, peak_range_bin]
        _mn, _mx = doppler_col.min(), doppler_col.max()
        doppler_col = (doppler_col - _mn) / (_mx - _mn + 1e-8)
        self._dt_buf = np.roll(self._dt_buf, -1, axis=1)
        self._dt_buf[:, -1] = doppler_col

        # ── Buffer for classification ──────────────────────────────────────────
        self._frame_buf.append(raw_frame)
        self._prev_frame = raw_frame

    def _classify(self):
        """Run KNN on the accumulated frame buffer every PRED_PERIOD frames.

        Uses the same preprocessing as knn_test.py preprocess_data: stack the
        PRED_PERIOD raw frames, concatenate real+imag as float32, L2-normalise.
        """
        if self._knn is None:
            return

        try:
            # Preprocessing must match knn_test.py preprocess_data:
            # concatenate real and imag parts as float32, then L2-normalise
            frames = np.stack(list(self._frame_buf), axis=0)
            vec = np.concatenate([frames.real.flatten(), frames.imag.flatten()]).astype(np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm

            label = self._knn.predict(vec)
            self._state = label.upper()

            # Confidence = fraction of k nearest neighbours with the same label
            dists = np.linalg.norm(self._knn.points - vec, axis=1,
                                   ord=self._knn.distanceType)
            k_idx = np.argsort(dists)[:self._knn.k]
            k_labels = self._knn.labels[k_idx]
            self._confidence = float(np.mean(k_labels == label))
            print(f"[classify] frame={self._frame_count}  label={label!r}  conf={self._confidence:.2f}")

        except Exception as e:
            print(f"[classify] {type(e).__name__}: {e}")

        # Append to timeline
        self._timeline.pop(0)
        self._timeline.append((self._state, self._confidence))

    # ── Background processing thread ──────────────────────────────────────────

    def _proc_loop(self):
        """Runs in a daemon thread: processes raw frames and posts display packets."""
        while True:
            # Process every frame in order so _frame_buf stays consecutive
            try:
                raw = self._q.get(timeout=0.05)
            except queue.Empty:
                continue

            self._process_frame(raw)
            self._frame_count += 1
            self._dwell_t += 1

            # FPS measured in processing thread for accuracy
            self._fps_frames += 1
            now = time.time()
            if now - self._last_fps_t >= 0.5:
                self._fps_val = self._fps_frames / (now - self._last_fps_t)
                self._fps_frames = 0
                self._last_fps_t = now

            if self._knn is not None and self._frame_count % PRED_PERIOD == 0:
                self._classify()
            elif self._knn is None and self._frame_count % PRED_PERIOD == 0:
                gesture_states = [k for k in _STATE_COLORS if k != '--']
                idx = (self._frame_count // PRED_PERIOD) % len(gesture_states)
                self._state = gesture_states[idx]
                self._confidence = 0.96 - np.random.uniform(0, 0.20)
                self._timeline.pop(0)
                self._timeline.append((self._state, self._confidence))

            if self._frame_count % PRED_PERIOD == 0:
                self._dwell_t = 0

            uptime = time.time() - self._t_start
            m, s = divmod(int(uptime), 60)
            pkt = dict(
                ra_map=self._ra_map,
                peak_angle=self._peak_angle,
                peak_range=self._peak_range,
                rt_buf=self._rt_buf,
                dt_buf=self._dt_buf,
                state=self._state,
                confidence=self._confidence,
                timeline=list(self._timeline),
                frame_count=self._frame_count,
                dwell_t=self._dwell_t,
                fps_val=self._fps_val,
                suptitle=(
                    f"Radar Attention Monitor  |  FPS: {self._fps_val:.1f}  |  "
                    f"Frame: {self._frame_count:06d}  |  Uptime: {m:02d}:{s:02d}  |  "
                    f"Queue: {self._q.qsize()}/{self._q.maxsize}"
                ),
            )

            # Keep only the latest packet — drop any stale one
            try:
                self._disp_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._disp_q.put_nowait(pkt)
            except queue.Full:
                pass

    # ── Animation update (GUI thread — no computation) ────────────────────────

    def update(self, frame_num):
        try:
            pkt = self._disp_q.get_nowait()
        except queue.Empty:
            return []

        # ── Panel 01: Range-Angle ──────────────────────────────────────────────
        self._im1.set_data(pkt['ra_map'])
        self._xhair_v.set_xdata([pkt['peak_angle'], pkt['peak_angle']])
        self._xhair_h.set_ydata([pkt['peak_range'], pkt['peak_range']])

        # ── Panel 02: Range-Time ───────────────────────────────────────────────
        self._im2.set_data(pkt['rt_buf'])
        self._peak_line.set_ydata([pkt['peak_range'], pkt['peak_range']])

        # ── Panel 03: Doppler-Time ─────────────────────────────────────────────
        self._im3.set_data(pkt['dt_buf'])

        # ── Panel 04: Attention State ──────────────────────────────────────────
        color = _STATE_COLORS.get(pkt['state'], '#4e5b6c')
        self._cls_text.set_text(_STATE_DISPLAY.get(pkt['state'], pkt['state']))
        self._cls_text.set_color(color)
        dwell_s = pkt['dwell_t'] / FPS
        self._cls_sub.set_text(f"dwell {dwell_s:.1f}s  ·  frame {pkt['frame_count']:06d}")

        conf_pct = int(pkt['confidence'] * 100)
        self._conf_pct_text.set_text(f"{conf_pct}%")
        self._conf_pct_text.set_color(color)
        self._conf_bar.set_width(0.92 * pkt['confidence'])
        self._conf_bar.set_facecolor(color)

        for i, entry in enumerate(pkt['timeline']):
            p = self._tl_patches[i]
            if entry is None:
                p.set_facecolor('#0a0e13')
                p.set_edgecolor('#1a232e')
                p.set_linestyle('--')
            else:
                st, cf = entry
                c = _STATE_COLORS.get(st, '#4e5b6c')
                p.set_facecolor(c)
                p.set_alpha(0.35 + 0.65 * cf)
                p.set_edgecolor('none')

        self._suptitle.set_text(pkt['suptitle'])

        return [self._im1, self._im2, self._im3,
                self._xhair_v, self._xhair_h, self._peak_line,
                self._cls_text, self._cls_sub, self._conf_pct_text,
                self._conf_bar, self._suptitle] + self._tl_patches

    # ── Entry point ────────────────────────────────────────────────────────────

    def run(self):
        try:
            self._fig.canvas.manager.set_window_title('Radar Attention Monitor')
        except Exception:
            pass

        self._anim = FuncAnimation(
            self._fig,
            self.update,
            interval=TICK_MS,
            blit=False,
            cache_frame_data=False,
        )

        def _on_close(event):
            if hasattr(self, '_anim') and self._anim is not None and self._anim.event_source is not None:
                self._anim.event_source.stop()

        self._fig.canvas.mpl_connect('close_event', _on_close)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()


# ── CLI entry point ────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Radar Attention Monitor dashboard')
    p.add_argument('--dummy',  action='store_true',
                   help='Generate synthetic frames (no hardware required)')
    p.add_argument('--model',  type=str, default='models/knn_model.pkl',
                   help='Path to pickled KNNClassifier (optional)')
    p.add_argument('--config', type=str, default='scripts/1843_config_lowres',
                   help='Radar config .lua (without extension)')
    return p.parse_args()


def main():
    args = parse_args()

    chirp_dict = dict(CHIRP_DICT_DEFAULTS)
    if not args.dummy:
        try:
            import utils.utility as utility
            chirp_dict = utility.read_radar_params(args.config + '.lua')
        except Exception as e:
            print(f"[dashboard] Could not load config ({e}), using defaults.")

    knn = _try_load_knn(args.model)
    if knn is not None:
        print(f"[dashboard] Loaded KNN model from {args.model}")
    else:
        print("[dashboard] No KNN model loaded — classifier panel shows simulated states.")

    frame_queue = queue.Queue(maxsize=10)

    if args.dummy:
        producer = DummyFrameProducer(frame_queue, chirp_dict)
        t = threading.Thread(target=producer.run, daemon=True)
        t.start()
        print("[dashboard] Running in DUMMY mode. Close the window to exit.")
    else:
        from src.capture.live_stream import LiveFrameProducer
        producer = LiveFrameProducer(frame_queue, chirp_dict, args.config)
        t = threading.Thread(target=producer.run, daemon=True)
        t.start()
        print("[dashboard] LIVE mode — streaming from mmWave Studio.")

    dash = RealtimeDashboard(frame_queue, chirp_dict, knn_model=knn)
    dash.run()


if __name__ == '__main__':
    main()
