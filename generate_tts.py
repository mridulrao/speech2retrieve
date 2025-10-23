"""
elevenlabs_tts.py
Generate speech with ElevenLabs and save as text_said.wav

Usage:
  python elevenlabs_tts.py --text "Hello from ElevenLabs!" \
      --voice-id "<your_voice_id>" \
      --model-id "eleven_multilingual_v2"

Environment:
  ELEVENLABS_API_KEY must be set in your environment.
"""

from dotenv import load_dotenv
load_dotenv()

import os
import re
import csv
import json
import argparse
from typing import List
import requests

API_BASE = "https://api.elevenlabs.io/v1"
DEFAULT_MODEL = "eleven_multilingual_v2"
OUTPUT_DIR = os.path.join("data", "elevenlabs")
DEFAULT_WAV_FMT = "wav_44100_16bit"
DEFAULT_VOICE_ID = "Xb7hH8MSUJpSbSDYk0k2"

def slugify_text(text: str) -> str:
    """'My name is Mridul' -> 'my_name_is_mridul' (safe for filenames)"""
    slug = re.sub(r'[^a-zA-Z0-9]+', '_', text.strip().lower())
    slug = re.sub(r'_+', '_', slug).strip('_')
    return slug[:80] or "speech"

def get_unique_filepath(base_dir: str, base_name: str, ext: str = ".wav") -> str:
    path = os.path.join(base_dir, base_name + ext)
    n = 1
    while os.path.exists(path):
        path = os.path.join(base_dir, f"{base_name}_{n}{ext}")
        n += 1
    return path

def read_inputs(args) -> List[str]:
    if args.text:
        return [t for t in args.text if t.strip()]
    if args.input:
        ext = os.path.splitext(args.input)[1].lower()
        with open(args.input, "r", encoding="utf-8") as f:
            if ext == ".txt":
                return [line.strip() for line in f if line.strip()]
            elif ext == ".json":
                data = json.load(f)
                if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
                    raise ValueError("JSON must be an array of strings.")
                return [x.strip() for x in data if x.strip()]
            elif ext == ".csv":
                reader = csv.DictReader(f)
                if "text" not in reader.fieldnames:
                    raise ValueError("CSV must have a 'text' column.")
                return [row["text"].strip() for row in reader if row.get("text", "").strip()]
            else:
                raise ValueError("Unsupported input file type. Use .txt, .json, or .csv.")
    raise ValueError("Provide at least one --text or an --input file.")

def synthesize_to_wav(session: requests.Session, api_key: str, text: str,
                      voice_id: str, model_id: str, wav_format: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base_name = slugify_text(text)
    out_path = get_unique_filepath(OUTPUT_DIR, base_name)

    url = f"{API_BASE}/text-to-speech/{voice_id}"
    headers = {"xi-api-key": api_key, "accept": "audio/wav", "content-type": "application/json"}
    payload = {
        "text": text,
        "model_id": model_id,
        "output_format": wav_format,
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }

    with session.post(url, headers=headers, json=payload, stream=True, timeout=90) as r:
        try:
            r.raise_for_status()
        except requests.HTTPError:
            try:
                print("[ERROR]", r.json())
            except Exception:
                print("[ERROR]", r.status_code, r.text[:500])
            raise
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    return out_path

def main():
    parser = argparse.ArgumentParser(description="Batch ElevenLabs TTS -> data/elevenlabs/*.wav")
    parser.add_argument("--voice-id", default=DEFAULT_VOICE_ID, help="ElevenLabs Voice ID")
    parser.add_argument("--model-id", default=DEFAULT_MODEL, help="Model ID (e.g., eleven_multilingual_v2)")
    parser.add_argument("--wav-format", default=DEFAULT_WAV_FMT, help="WAV format (e.g., wav_44100_16bit)")
    parser.add_argument("--text", action="append", help="Prompt text to synthesize (repeatable)")
    parser.add_argument("--input", help="Path to .txt | .json | .csv with prompts")
    args = parser.parse_args()

    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY in environment.")

    texts = read_inputs(args)
    print(f"[INFO] {len(texts)} prompts to synthesize → {OUTPUT_DIR}")

    session = requests.Session()
    for i, t in enumerate(texts, 1):
        fn = slugify_text(t) + ".wav"
        print(f"[{i}/{len(texts)}] {t!r} -> {fn}")
        out_path = synthesize_to_wav(session, api_key, t, args.voice_id, args.model_id, args.wav_format)
        print(f"     Saved: {out_path}")

if __name__ == "__main__":
    main()


