import os
import re
import json
import csv
import torch
import numpy as np
import soundfile as sf
import librosa
from transformers import pipeline

os.environ["USE_TF"] = "0"

TARGET_SR = 44100
OUT_DIR = "dataset/finetune_clips"
os.makedirs(OUT_DIR, exist_ok=True)

def fix_language(fpath):
    parts = [p.lower() for p in fpath.replace("\\", "/").split("/")]
    fname = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else ""
    for check in (parent, fname):
        if "english" in check or re.search(r"en\d*\.wav$", check):
            return "english"
        if "hindi" in check or re.search(r"hn\d*\.wav$", check):
            return "hindi"
        if "kannada" in check or re.search(r"kn\d*\.wav$", check):
            return "kannada"
        if "marathi" in check or re.search(r"mh\d*\.wav$", check):
            return "marathi"
    return "english"

def split_by_silence(audio, sr, min_dur=1.8, max_dur=15.0):
    intervals = librosa.effects.split(audio, top_db=32, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        return []

    # Merge intervals that are close together (< 0.45s gap) or too short, up to max_dur
    merged = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        gap = (start - cur_end) / sr
        new_dur = (end - cur_start) / sr
        cur_dur = (cur_end - cur_start) / sr
        if (gap < 0.45 or cur_dur < min_dur) and new_dur <= max_dur:
            cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))

    # Filter and pad slightly (0.1s)
    pad = int(0.1 * sr)
    clips = []
    for s, e in merged:
        dur = (e - s) / sr
        if min_dur <= dur <= max_dur:
            s_pad = max(0, s - pad)
            e_pad = min(len(audio), e + pad)
            clips.append(audio[s_pad:e_pad])
    return clips

def has_repetition_loop(text):
    words = text.split()
    if len(words) >= 6:
        for i in range(len(words) - 3):
            if words[i] == words[i+1] == words[i+2] == words[i+3]:
                return True
    return False

def make_desc(speaker):
    return (
        f"{speaker} speaks in a clear, natural and calm voice at a moderate speed "
        "and moderate pitch. The recording is of very high quality, "
        "with the speaker's voice sounding clear and very close up."
    )

def main():
    with open("dataset/whisper_segments.json", encoding="utf-8") as f:
        files_meta = json.load(f)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper large-v3 on {device}...")
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-large-v3",
        torch_dtype=torch.float16 if "cuda" in device else torch.float32,
        device=device,
    )

    rows = []
    clip_idx = 0

    for f_num, r in enumerate(files_meta, 1):
        fpath = r["file"]
        lang = fix_language(fpath)
        gender = r["est_gender"]
        speaker = "Arjun" if gender == "Male" else "Ananya"

        audio, sr = sf.read(fpath)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32)
        if sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
            sr = TARGET_SR

        # Normalize peak gently
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak * 0.95

        sub_clips = split_by_silence(audio, sr)
        for sub in sub_clips:
            out = asr(
                {"raw": sub, "sampling_rate": sr},
                generate_kwargs={"task": "transcribe", "language": lang},
            )
            text = out["text"].strip()
            if len(text) < 4 or has_repetition_loop(text):
                continue

            clip_idx += 1
            clip_name = f"clip_{clip_idx:04d}.wav"
            clip_path = os.path.join(OUT_DIR, clip_name)
            sf.write(clip_path, sub, sr)

            dur = round(len(sub) / sr, 2)
            rows.append({
                "audio_path": clip_path,
                "language": lang,
                "gender": gender,
                "speaker": speaker,
                "description": make_desc(speaker),
                "text": text,
                "duration": dur,
                "source_file": os.path.basename(fpath),
            })

        print(f"[{f_num}/{len(files_meta)}] {os.path.basename(fpath)} ({lang}, {speaker}) -> {len(sub_clips)} clips")

    meta_path = "dataset/finetune_metadata.csv"
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "language", "gender", "speaker", "description", "text", "duration", "source_file"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone! Created {len(rows)} clean training clips in {OUT_DIR}/")
    print(f"Metadata saved to {meta_path}")

if __name__ == "__main__":
    main()