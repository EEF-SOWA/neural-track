#!/usr/bin/env python3
"""Fetch a labelled subset of the SonicMaster dataset (HF amaai-lab/SonicMasterDataset).

Downloads `count` degraded/original 30 s pairs, converts both sides to 16-bit stereo
WAV via ffmpeg, and stores them as data/sonicmaster/<id>_in.wav and <id>_gt.wav.

License: CC BY 2.0 (HF cardData), verified via the HF API on 2026-11-11.
Underlying audio originates from Jamendo; attribution: cite the SonicMaster paper
(arXiv:2508.03448, ICML 2026) and the Jamendo source when redistributing derivatives.

Usage: python3 data/fetch_sonicmaster.py [count] [start_offset]
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import urllib.parse

DATASET = "amaai-lab/SonicMasterDataset"
OUT_DIR = os.path.join(os.path.dirname(__file__), "sonicmaster")
ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset="
    + urllib.parse.quote(DATASET, safe="")
    + "&config=default&split=train&offset={offset}&length=100"
)


def retry(fn, attempts=6):
    """Run fn() with exponential backoff; datasets-server throws transient 5xx/429."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
            last = exc
            wait = min(2**i * 2, 30)
            print(f"[retry {i + 1}/{attempts}] {exc} -- sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise last


def fetch_rows(offset: int):
    url = ROWS_URL.format(offset=offset)
    with retry(lambda: urllib.request.urlopen(url, timeout=60)) as r:
        return json.load(r)


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "neural-master-data/0.1"})
    with retry(lambda: urllib.request.urlopen(req, timeout=120)) as r:
        return r.read()


def flac_bytes_to_wav(flac: bytes, wav_path: str) -> None:
    """Decode FLAC bytes straight to 16-bit stereo WAV via ffmpeg stdin (no temp files)."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", "pipe:0",
         "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", wav_path],
        input=flac, check=True,
    )


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    os.makedirs(OUT_DIR, exist_ok=True)

    have = 0
    offset = start
    while have < count:
        page = fetch_rows(offset)
        rows = page.get("rows", [])
        if not rows:
            print(f"no more rows at offset {offset}", flush=True)
            break
        for entry in rows:
            if have >= count:
                break
            row = entry["row"]
            rid = row["id"]
            in_wav = os.path.join(OUT_DIR, f"{rid}_in.wav")
            gt_wav = os.path.join(OUT_DIR, f"{rid}_gt.wav")
            if os.path.exists(in_wav) and os.path.exists(gt_wav):
                have += 1
                continue
            try:
                in_url = row["input_flac"][0]["src"]
                gt_url = row["gt_flac"][0]["src"]
                flac_bytes_to_wav(download_bytes(in_url), in_wav)
                flac_bytes_to_wav(download_bytes(gt_url), gt_wav)
                have += 1
                print(f"[{have}/{count}] {rid} ok", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[skip] {rid}: {exc}", flush=True)
        offset += len(rows)
    print(f"done: {have} pairs in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
