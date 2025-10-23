import argparse
import logging
import queue
import sys
import threading
from pathlib import Path
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf

def list_devices_and_exit():
    print(sd.query_devices())
    sys.exit(0)

def input_listener(stop_event, save_event, quit_event):
    """
    Blank Enter => SAVE current utterance.
    'q' + Enter => QUIT.
    """
    print(">> Press Enter to STOP & SAVE current utterance; type 'q' + Enter to quit.")
    while not stop_event.is_set():
        try:
            s = input()
        except EOFError:
            quit_event.set()
            return
        if s.strip().lower() == 'q':
            quit_event.set()
            return
        else:
            save_event.set()

def main():
    ap = argparse.ArgumentParser(description="Record WAKE utterances (press Enter to save each).")
    ap.add_argument("--out_dir", type=Path, default=Path("data/wake"),
                    help="Base directory to save wake clips")
    ap.add_argument("--sr", type=int, default=16000, help="Sample rate")
    ap.add_argument("--device", type=str, default=None, help="Input device name or index")
    ap.add_argument("--channels", type=int, default=1, help="Number of channels")
    ap.add_argument("--prefix", type=str, default="wake_mridul", help="Filename prefix")
    ap.add_argument("--blocksize", type=int, default=160, help="Frames per read (10ms @16k)")
    ap.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    args = ap.parse_args()

    if args.list_devices:
        list_devices_and_exit()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    # Create a unique timestamped session directory to avoid overwrites
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session_dir = args.out_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = session_dir
    logging.info(f"Session directory: {args.out_dir}")

    audio_q = queue.Queue()
    stop_event = threading.Event()
    save_event = threading.Event()
    quit_event = threading.Event()

    # Input thread for Enter/q control
    t_in = threading.Thread(target=input_listener, args=(stop_event, save_event, quit_event), daemon=True)
    t_in.start()

    # Buffer accumulates the current utterance until Enter is pressed
    buf = np.zeros(0, dtype=np.float32)
    file_idx = 0

    def audio_cb(indata, frames, time_info, status):
        if status:
            logging.warning(f"Input status: {status}")
        audio_q.put(indata.copy())

    logging.info(f"Opening input stream (device={args.device}) at {args.sr} Hz, {args.channels} ch")
    with sd.InputStream(
        samplerate=args.sr,
        channels=args.channels,
        dtype="float32",
        blocksize=args.blocksize,
        callback=audio_cb,
        device=args.device
    ):
        logging.info("Listening... Say your wake phrase + command. Press Enter to save each utterance.")
        try:
            while not quit_event.is_set():
                try:
                    chunk = audio_q.get(timeout=0.1)
                    chunk = chunk[:, 0] if args.channels > 1 else chunk.squeeze()
                    buf = np.concatenate([buf, chunk])
                except queue.Empty:
                    pass

                if save_event.is_set():
                    save_event.clear()
                    if buf.size == 0:
                        logging.info("Nothing recorded yet; skipping save.")
                        continue

                    # Save exactly what you spoke up to Enter press
                    out_path = args.out_dir / f"{args.prefix}_{file_idx:04d}.wav"
                    sf.write(out_path.as_posix(), buf, args.sr, subtype="PCM_16")
                    logging.info(f"Saved utterance: {out_path}  (len={len(buf)/args.sr:.2f}s)")
                    file_idx += 1

                    # Reset for the next utterance, continue listening
                    buf = np.zeros(0, dtype=np.float32)

        except KeyboardInterrupt:
            logging.info("Interrupted by user (Ctrl+C).")
        finally:
            stop_event.set()

    logging.info("Exiting. Bye!")

if __name__ == "__main__":
    main()
