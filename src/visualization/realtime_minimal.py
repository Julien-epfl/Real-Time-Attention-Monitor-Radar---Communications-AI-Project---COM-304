"""
Minimal real-time attention monitor — prediction panel only.

No live plots, no signal processing — just KNN classification displayed
as a large state label + confidence bar + 30-second timeline.
Removes ~80% of the rendering load vs the full dashboard.

Usage:
    python src/visualization/realtime_minimal.py --dummy
    python src/visualization/realtime_minimal.py --model models/knn_model.pkl
"""

import os
import sys
import queue
import time
import argparse
import threading
import pickle
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

# ── State colours (matches full dashboard) ────────────────────────────────────
_STATE_COLORS = {
    'SITTING STILL': '#4ade80',
    'WRITTING':      '#86efac',
    'HAND RISING':   '#60a5fa',
    'STADING UP':    '#93c5fd',
    'HEAD NODDING':  '#fbbf24',
    'PHONE':         '#fb923c',
    '--':            '#4e5b6c',
}
_STATE_FAMILY = {
    'SITTING STILL': 'ATTENTIVE',
    'WRITTING':      'ATTENTIVE',
    'HAND RISING':   'ACTIVE',
    'STADING UP':    'ACTIVE',
    'HEAD NODDING':  'DISTRACTED',
    'PHONE':         'DISTRACTED',
}
_FAMILY_COLORS = {
    'ATTENTIVE':  '#4ade80',
    'DISTRACTED': '#fb923c',
    'ACTIVE':     '#60a5fa',
}

# ── Constants ─────────────────────────────────────────────────────────────────
FPS              = 20
TICK_MS          = 1000 // FPS
WINDOW_FRAMES    = 25   # classification window size — must match training
PRED_STEP        = 5    # sliding step: classify every N frames (250 ms)
SMOOTH_N         = 5    # majority-vote over last N raw predictions (~1.25 s)
PRED_PERIOD      = 25   # timeline cadence
TIMELINE_SECONDS = 30
CONF_THRESHOLD   = 0.65

CHIRP_DICT_DEFAULTS = {
    'num_rx': 4, 'num_tx': 3,
    'samples_per_chirp': 256,
    'periodicity': 50.0,
    'chirp_loops': 64,
    'sample_rate': 5e6,
    'range_res': 2.0 / 64,
}


# ── KNN loader ────────────────────────────────────────────────────────────────
def _try_load_knn(path):
    if path and os.path.exists(path):
        try:
            src_dir = os.path.join(os.path.dirname(__file__), '..')
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            with open(path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f'[minimal] Could not load model: {e}')
    return None


# ── Dummy frame producer ──────────────────────────────────────────────────────
class DummyFrameProducer:
    def __init__(self, frame_queue, chirp_dict, fps=FPS):
        self._q      = frame_queue
        self._fps    = fps
        self._t      = 0
        self._idx    = 0
        self._frames = 0
        self._states = [k for k in _STATE_COLORS if k != '--']
        self._schedule = [8 * fps] * len(self._states)
        self._shape  = (
            int(chirp_dict.get('chirp_loops', 64)),
            int(chirp_dict.get('num_rx', 4)),
            int(chirp_dict.get('samples_per_chirp', 256)),
        )

    def run(self):
        period = 1.0 / self._fps
        while True:
            self._t += 1
            self._frames += 1
            if self._frames >= self._schedule[self._idx]:
                self._idx = (self._idx + 1) % len(self._states)
                self._frames = 0
            family = _STATE_FAMILY.get(self._states[self._idx], 'ATTENTIVE')
            jitter = {'ATTENTIVE': 0.1, 'DISTRACTED': 0.4, 'ACTIVE': 1.0}[family]
            frame  = (np.random.randn(*self._shape) +
                      1j * np.random.randn(*self._shape)) * jitter
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                pass
            time.sleep(period)


# ── Minimal dashboard ─────────────────────────────────────────────────────────
class MinimalDashboard:
    def __init__(self, frame_queue, chirp_dict, knn_model=None):
        self._q          = frame_queue
        self._cd         = {**CHIRP_DICT_DEFAULTS, **chirp_dict}
        self._knn        = knn_model
        self._frame_buf    = deque(maxlen=WINDOW_FRAMES)
        self._pred_history = deque(maxlen=SMOOTH_N)
        self._state        = '--'
        self._confidence   = 0.0
        self._dwell_t      = 0
        self._frame_count  = 0
        self._t_start      = time.time()
        n_tl = int(TIMELINE_SECONDS * FPS / PRED_PERIOD)
        self._timeline   = [None] * n_tl

        # Background thread for classification
        self._proc_q = queue.Queue(maxsize=1)
        threading.Thread(target=self._proc_loop, daemon=True).start()

        self._build_figure()

    def _build_figure(self):
        plt.style.use('dark_background')
        self._fig, ax = plt.subplots(figsize=(7, 6), facecolor='#07090b')
        ax.set_facecolor('#0d1218')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axis('off')

        # ── Family banner (top strip) ──────────────────────────────────────────
        self._banner = ax.add_patch(
            Rectangle((0, 0.92), 1, 0.08, transform=ax.transAxes,
                       facecolor='#1a232e', lw=0))
        self._family_text = ax.text(
            0.5, 0.96, 'ATTENTION MONITOR', transform=ax.transAxes,
            ha='center', va='center', fontsize=11, fontweight='bold',
            color='#4e5b6c', fontfamily='monospace')

        # ── Main state label ───────────────────────────────────────────────────
        self._state_text = ax.text(
            0.5, 0.70, '--', transform=ax.transAxes,
            ha='center', va='center',
            fontsize=36, fontweight='bold',
            color='#4e5b6c', fontfamily='monospace')

        # ── Dwell / frame sub-label ────────────────────────────────────────────
        self._sub_text = ax.text(
            0.5, 0.57, '', transform=ax.transAxes,
            ha='center', va='center',
            fontsize=9, color='#4e5b6c', fontfamily='monospace')

        # ── Confidence bar ─────────────────────────────────────────────────────
        ax.text(0.05, 0.50, 'CONFIDENCE', transform=ax.transAxes,
                fontsize=8, color='#4e5b6c', fontfamily='monospace')
        self._conf_pct = ax.text(
            0.95, 0.50, '0%', transform=ax.transAxes, ha='right',
            fontsize=10, fontweight='bold', color='#4e5b6c', fontfamily='monospace')

        bar_y, bar_h = 0.44, 0.04
        ax.add_patch(Rectangle((0.05, bar_y), 0.90, bar_h,
                                transform=ax.transAxes,
                                facecolor='#0a0e13', edgecolor='#1a232e', lw=0.8))
        self._conf_bar = ax.add_patch(
            Rectangle((0.05, bar_y), 0, bar_h,
                       transform=ax.transAxes, facecolor='#4e5b6c', lw=0))
        tau_x = 0.05 + 0.90 * CONF_THRESHOLD
        ax.plot([tau_x, tau_x], [bar_y, bar_y + bar_h],
                transform=ax.transAxes, color='white', lw=1.0, alpha=0.5)
        ax.text(tau_x, bar_y + bar_h + 0.015, 'τ', transform=ax.transAxes,
                ha='center', fontsize=8, color='#4e5b6c')

        # ── Timeline ──────────────────────────────────────────────────────────
        n_tl = len(self._timeline)
        ax.text(0.05, 0.385, 'LAST 30s  ·  PREDICTIONS',
                transform=ax.transAxes, fontsize=7,
                color='#4e5b6c', fontfamily='monospace')
        block_w, block_h, block_y = 0.90 / n_tl, 0.05, 0.31
        self._tl_patches = []
        for i in range(n_tl):
            bx = 0.05 + i * block_w
            r = ax.add_patch(Rectangle((bx, block_y), block_w - 0.003, block_h,
                                        transform=ax.transAxes,
                                        facecolor='#0a0e13',
                                        edgecolor='#1a232e', lw=0.5))
            self._tl_patches.append(r)
        ax.text(0.05, block_y - 0.045, '-30s', transform=ax.transAxes,
                fontsize=6, color='#4e5b6c', fontfamily='monospace')
        ax.text(0.36, block_y - 0.045, '-20s', transform=ax.transAxes,
                fontsize=6, color='#4e5b6c', fontfamily='monospace')
        ax.text(0.66, block_y - 0.045, '-10s', transform=ax.transAxes,
                fontsize=6, color='#4e5b6c', fontfamily='monospace')
        ax.text(0.94, block_y - 0.045, 'now', transform=ax.transAxes,
                fontsize=6, color='#4e5b6c', fontfamily='monospace', ha='right')

        # ── Legend ────────────────────────────────────────────────────────────
        items = [(k, v) for k, v in _STATE_COLORS.items() if k != '--']
        row1, row2 = items[:3], items[3:]
        for row_i, row in enumerate([row1, row2]):
            ry = 0.17 - row_i * 0.07
            for col_i, (state, col) in enumerate(row):
                lx = 0.05 + col_i * 0.31
                ax.add_patch(Rectangle((lx, ry), 0.013, 0.024,
                                        transform=ax.transAxes,
                                        facecolor=col, lw=0))
                ax.text(lx + 0.020, ry + 0.012, state, transform=ax.transAxes,
                        fontsize=6, color='#8593a4',
                        fontfamily='monospace', va='center')

        self._suptitle = self._fig.suptitle(
            'Radar Attention Monitor  |  FPS: 0.0  |  Frame: 0',
            color='#d8e2ee', fontsize=8, y=0.99)

        self._fig.patch.set_facecolor('#07090b')
        self._ax = ax

    # ── Background processing thread ──────────────────────────────────────────
    def _proc_loop(self):
        fps_frames = 0
        fps_t      = time.time()
        fps_val    = 0.0

        while True:
            # Drain queue — take the newest frame, discard stale ones
            frame = None
            try:
                while True:
                    frame = self._q.get_nowait()
            except queue.Empty:
                pass

            if frame is None:
                time.sleep(0.005)
                continue

            self._frame_buf.append(frame)
            self._frame_count += 1
            self._dwell_t += 1

            # FPS
            fps_frames += 1
            now = time.time()
            if now - fps_t >= 0.5:
                fps_val    = fps_frames / (now - fps_t)
                fps_frames = 0
                fps_t      = now

            # Sliding-window classification every PRED_STEP frames
            if self._frame_count % PRED_STEP == 0:
                if self._knn is not None and len(self._frame_buf) == WINDOW_FRAMES:
                    try:
                        frames    = np.stack(list(self._frame_buf), axis=0)
                        vec       = np.concatenate([frames.real.flatten(),
                                                    frames.imag.flatten()]).astype(np.float32)
                        norm      = np.linalg.norm(vec)
                        if norm > 0:
                            vec /= norm
                        raw_label = self._knn.predict(vec)
                        self._pred_history.append(raw_label)
                        # Majority-vote over recent predictions
                        vals, counts    = np.unique(list(self._pred_history), return_counts=True)
                        label           = vals[np.argmax(counts)]
                        self._state     = label.upper()
                        self._confidence = float(np.max(counts) / len(self._pred_history))
                    except Exception:
                        pass
                elif self._knn is None:
                    states = [k for k in _STATE_COLORS if k != '--']
                    self._state = states[(self._frame_count // PRED_STEP) % len(states)]
                    self._confidence = 0.96 - np.random.uniform(0, 0.20)

            # Push to timeline every PRED_PERIOD frames
            if self._frame_count % PRED_PERIOD == 0:
                self._timeline.pop(0)
                self._timeline.append((self._state, self._confidence))
                self._dwell_t = 0

            uptime = time.time() - self._t_start
            m, s   = divmod(int(uptime), 60)
            pkt = dict(
                state=self._state,
                confidence=self._confidence,
                timeline=list(self._timeline),
                frame_count=self._frame_count,
                dwell_t=self._dwell_t,
                fps=fps_val,
                uptime=f'{m:02d}:{s:02d}',
            )
            try:
                self._proc_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._proc_q.put_nowait(pkt)
            except queue.Full:
                pass

    # ── Animation update (GUI thread) ─────────────────────────────────────────
    def update(self, _):
        try:
            pkt = self._proc_q.get_nowait()
        except queue.Empty:
            return []

        state = pkt['state']
        color = _STATE_COLORS.get(state, '#4e5b6c')
        family = _STATE_FAMILY.get(state, '')
        f_color = _FAMILY_COLORS.get(family, '#4e5b6c')

        self._banner.set_facecolor(f_color + '22')  # translucent family tint
        self._family_text.set_text(f'  {family}  ' if family else 'ATTENTION MONITOR')
        self._family_text.set_color(f_color if family else '#4e5b6c')

        self._state_text.set_text(state)
        self._state_text.set_color(color)

        dwell_s = pkt['dwell_t'] / FPS
        self._sub_text.set_text(
            f"dwell {dwell_s:.1f}s  ·  frame {pkt['frame_count']:06d}  ·  uptime {pkt['uptime']}")

        conf = pkt['confidence']
        self._conf_pct.set_text(f"{int(conf * 100)}%")
        self._conf_pct.set_color(color)
        self._conf_bar.set_width(0.90 * conf)
        self._conf_bar.set_facecolor(color)

        for i, entry in enumerate(pkt['timeline']):
            p = self._tl_patches[i]
            if entry is None:
                p.set_facecolor('#0a0e13')
                p.set_edgecolor('#1a232e')
            else:
                st, cf = entry
                c = _STATE_COLORS.get(st, '#4e5b6c')
                p.set_facecolor(c if cf >= CONF_THRESHOLD else c + '55')
                p.set_edgecolor(c)

        self._suptitle.set_text(
            f"Radar Attention Monitor  |  FPS: {pkt['fps']:.1f}  |  "
            f"Frame: {pkt['frame_count']:06d}  |  Uptime: {pkt['uptime']}")

        return []

    def run(self):
        self._anim = FuncAnimation(
            self._fig, self.update,
            interval=TICK_MS, blit=False, cache_frame_data=False)

        def _on_close(event):
            if self._anim is not None and self._anim.event_source is not None:
                self._anim.event_source.stop()
        self._fig.canvas.mpl_connect('close_event', _on_close)
        plt.tight_layout()
        plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description='Minimal radar attention monitor')
    p.add_argument('--dummy',  action='store_true',
                   help='Synthetic frames — no hardware required')
    p.add_argument('--model',  type=str, default='models/knn_model.pkl')
    p.add_argument('--config', type=str, default='scripts/1843_config_lowres')
    return p.parse_args()


def main():
    args = parse_args()

    chirp_dict = dict(CHIRP_DICT_DEFAULTS)
    if not args.dummy:
        try:
            import utils.utility as utility
            chirp_dict = utility.read_radar_params(args.config + '.lua')
        except Exception as e:
            print(f'[minimal] Could not load config ({e}), using defaults.')

    knn = _try_load_knn(args.model)
    if knn is not None:
        print(f'[minimal] Loaded KNN model from {args.model}')
    else:
        print('[minimal] No model loaded — simulated states.')

    frame_queue = queue.Queue(maxsize=10)

    if args.dummy:
        producer = DummyFrameProducer(frame_queue, chirp_dict)
        threading.Thread(target=producer.run, daemon=True).start()
        print('[minimal] DUMMY mode. Close the window to exit.')
    else:
        from src.capture.live_stream import LiveFrameProducer
        producer = LiveFrameProducer(frame_queue, chirp_dict, args.config)
        threading.Thread(target=producer.run, daemon=True).start()
        print('[minimal] Live mode. Close the window to exit.')

    MinimalDashboard(frame_queue, chirp_dict, knn_model=knn).run()


if __name__ == '__main__':
    main()
