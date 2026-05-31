"""
Live radar frame producer for the real-time dashboard.

Connects to mmWave Studio via the RSTD API, triggers rolling batch
captures (BATCH_FRAMES frames each), parses the .bin files written by
the DCA1000 capture card, and pushes each complex ADC frame onto a
queue.Queue consumed by RealtimeDashboard.

Design
------
Two daemon threads overlap work so the pipeline stays near real-time:

  capture thread  ──► parses batch N+1 while push thread streams batch N
  push thread     ──► pushes frames at the radar frame rate (periodicity ms)

Timing (lowres config: PERIODICITY=20 ms, BATCH_FRAMES=20):
  - capture + parse  ≈ 450 ms  (400 ms of actual radar time + overhead)
  - push 20 frames   ≈ 400 ms  (20 × 20 ms sleep)
  After the first batch the two phases overlap → near real-time output.

Requirements
------------
  - mmWave Studio 02.01.01.00 running on this machine
  - RSTD network port active (RSTD.NetStart() in mmWave Studio console)
  - DCA1000 capture card connected and powered
  - pythonnet installed:  pip install pythonnet
  - TI mmWave Studio DLL at the path in utils/radar.py
"""

import os
import sys
import re
import time
import queue
import shutil
import tempfile
import threading

import numpy as np

# Project root (two levels up from src/capture/)
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

BATCH_FRAMES  = 25   # frames per radar capture batch — must equal NUM_FRAMES in lua config.
                     # Must equal WINDOW_FRAMES in app.py so one batch = one classification window.
RECORD_SCRIPT = os.path.join(_ROOT, 'scripts', '1843_record.lua')
SCRIPTS_DIR   = os.path.join(_ROOT, 'scripts')


# ── helpers ────────────────────────────────────────────────────────────────────

def _patch_num_frames(config_lua_path, n_frames):
    """Return path to a temp .lua copy with NUM_FRAMES replaced by n_frames."""
    with open(config_lua_path, 'r') as f:
        content = f.read()
    content = re.sub(r'NUM_FRAMES\s*=\s*\d+', f'NUM_FRAMES = {n_frames}', content)
    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.lua', delete=False, encoding='utf-8')
    tmp.write(content)
    tmp.close()
    return tmp.name


def _wait_for_file(path, min_bytes, timeout=12.0, poll=0.05):
    """Block until path exists and has at least min_bytes, or until timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if os.path.getsize(path) >= min_bytes:
                return True
        except OSError:
            pass
        time.sleep(poll)
    return False


def _bytes_per_batch(chirp_dict):
    """Expected .bin file size for BATCH_FRAMES frames (bytes)."""
    chirps  = int(chirp_dict.get('num_tx', 3)) * int(chirp_dict.get('chirp_loops', 1))
    rx      = int(chirp_dict.get('num_rx', 4))
    samples = int(chirp_dict.get('samples_per_chirp', 128))
    # 4 bytes per complex sample: int16 I + int16 Q
    return chirps * rx * samples * 4 * BATCH_FRAMES


# ── producer class ─────────────────────────────────────────────────────────────

class LiveFrameProducer:
    """
    Streams live radar frames to a queue.Queue for RealtimeDashboard.

    Parameters
    ----------
    frame_queue : queue.Queue
        Output queue consumed by RealtimeDashboard.
    chirp_dict  : dict
        Radar config returned by utility.read_radar_params().
    config_path : str
        Path to the radar .lua config WITHOUT the .lua extension
        (e.g. 'scripts/1843_config_lowres').
    """

    def __init__(self, frame_queue: queue.Queue, chirp_dict: dict, config_path: str):
        self._q            = frame_queue
        self._cd           = chirp_dict
        self._config       = config_path
        self._frame_period = float(chirp_dict.get('periodicity', 20.0)) / 1000.0
        # Internal buffer between capture and push threads (2 batches max)
        self._parsed_q     = queue.Queue(maxsize=2)

    # ── capture thread ─────────────────────────────────────────────────────────

    def _capture_loop(self, radar_obj, tmp_dir, chirp_dict_batch, expected_bytes):
        import utils.save_adc_data as sd
        from utils.singlechip_raw_data_reader_example import TI_PROCESSOR

        batch_idx = 0
        while True:
            exp_name = f'live_{batch_idx:06d}'
            bin_path = os.path.join(tmp_dir, f'{exp_name}_Raw_0.bin')

            # Remove any stale file from a previous attempt
            try:
                os.remove(bin_path)
            except FileNotFoundError:
                pass

            # Trigger one batch capture
            try:
                radar_obj.mmwave_capture(exp_name, tmp_dir, RECORD_SCRIPT)
            except Exception as exc:
                print(f'[live] mmwave_capture error (batch {batch_idx}): {exc}')
                time.sleep(1.0)
                continue

            # Wait for DCA1000 to finish writing the .bin file
            if not _wait_for_file(bin_path, expected_bytes):
                print(f'[live] WARNING: batch {batch_idx} timed out — skipping.')
                batch_idx += 1
                continue

            # Short drain wait for DCA1000 FIFO flush
            time.sleep(0.05)

            # Parse .bin → list of complex frames
            try:
                mmwave_dict, setup_dict, _, _ = sd.process_json_files(
                    SCRIPTS_DIR, chirp_dict_batch, tmp_dir, exp_name)
                processor = TI_PROCESSOR()
                raw_frames, = processor.rawDataReader(
                    setup_dict, mmwave_dict,
                    os.path.join(tmp_dir, exp_name),
                    os.path.join(tmp_dir, f'rdc_{batch_idx % 4}.mat'))
                del processor  # release file handles before we delete the .bin
            except Exception as exc:
                print(f'[live] parse error (batch {batch_idx}): {exc}')
                batch_idx += 1
                continue

            # Hand off to push thread (blocks if push thread is 2 batches behind)
            self._parsed_q.put(raw_frames)

            try:
                os.remove(bin_path)
            except Exception:
                pass

            batch_idx += 1

    # ── push thread (runs in the producer daemon thread itself) ────────────────

    def _push_loop(self):
        while True:
            frames = self._parsed_q.get()  # blocks until a batch is ready
            for frame in frames:
                try:
                    self._q.put_nowait(frame)
                except queue.Full:
                    pass  # dashboard drains the queue; drop the overflow frame
                time.sleep(self._frame_period)

    # ── entry point ────────────────────────────────────────────────────────────

    def run(self):
        """
        Called from a daemon thread by the dashboard.
        Sets up the radar, starts the capture thread, then runs the push loop.
        """
        try:
            from utils.radar import radar as RadarClient
        except ImportError as exc:
            print(f'[live] Cannot import radar client: {exc}')
            print('[live] Make sure pythonnet is installed: pip install pythonnet')
            return

        chirp_dict_batch = {**self._cd, 'num_frames': BATCH_FRAMES}
        expected_bytes   = _bytes_per_batch(self._cd)

        frame_ms = BATCH_FRAMES * self._frame_period * 1000
        print(f'[live] Batch size: {BATCH_FRAMES} frames '
              f'({frame_ms:.0f} ms, {expected_bytes // 1024} KB per batch)')

        print('[live] Patching config for batch capture...')
        tmp_config = _patch_num_frames(self._config + '.lua', BATCH_FRAMES)

        print('[live] Connecting to mmWave Studio...')
        try:
            radar_obj = RadarClient()
        except Exception as exc:
            print(f'[live] Cannot connect to mmWave Studio: {exc}')
            print('[live] Ensure mmWave Studio is open and the RSTD port is running.')
            print('[live]   In mmWave Studio console: RSTD.NetClose()  then  RSTD.NetStart()')
            os.remove(tmp_config)
            return

        print(f'[live] Configuring radar ({BATCH_FRAMES} frames/batch)...')
        try:
            radar_obj.mmwave_config(tmp_config)
        except Exception as exc:
            print(f'[live] mmwave_config failed: {exc}')
            os.remove(tmp_config)
            return

        tmp_dir = os.path.join(_ROOT, 'tmp', 'live_capture')
        os.makedirs(tmp_dir, exist_ok=True)
        print(f'[live] Temp capture dir: {tmp_dir}')
        print('[live] Streaming started. Close the dashboard window to stop.\n')

        capture_t = threading.Thread(
            target=self._capture_loop,
            args=(radar_obj, tmp_dir, chirp_dict_batch, expected_bytes),
            daemon=True,
        )
        capture_t.start()

        try:
            self._push_loop()   # blocks; push loop runs in this thread
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            try:
                os.remove(tmp_config)
            except Exception:
                pass
