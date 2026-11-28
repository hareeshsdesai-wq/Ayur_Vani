import os
import glob
import json
import torch
import soundfile as sf
from transformers import pipeline

os.environ["USE_TF"] = "0"

def infer_language(filepath):
    p = filepath.lower()
    if "english" in p or "en." in p or "en1" in p or "en2" in p or "en3" in p:
        return "english"
    if "hindi" in p or "hn" in p:
        return "hindi"
    if "kannada" in p or "kn" in p:
        return "kannada"
    if "marathi" in p or "mh" in p:
        return "marathi"
    return None

def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper large-v3 on {device}...")
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-large-v3",
        torch_dtype=torch.float16 if "cuda" in device else torch.float32,
        device=device,
    )

    wav_files = sorted(glob.glob("Complete Audio Dataset - Copy/**/*.wav", recursive=True))
    print(f"Found {len(wav_files)} WAV files. Starting transcription...")

    results = []
    for idx, fpath in enumerate(wav_files, 1):
        lang = infer_language(fpath)
        audio, sr = sf.read(fpath)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # convert stereo to mono

        duration = len(audio) / sr
        kwargs = {"task": "transcribe"}
        if lang:
            kwargs["language"] = lang

        out = asr(
            {"raw": audio.astype("float32"), "sampling_rate": sr},
            return_timestamps=True,
            generate_kwargs=kwargs,
        )

        chunks = out.get("chunks", [])
        results.append({
            "file": fpath,
            "language": lang,
            "sample_rate": sr,
            "duration": round(duration, 2),
            "full_text": out["text"].strip(),
            "chunks": chunks,
        })
        print(f"[{idx}/{len(wav_files)}] ({lang}) {os.path.basename(fpath)} -> {len(chunks)} segments ({duration:.1f}s)")

    out_path = "dataset/whisper_segments.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total_chunks = sum(len(r["chunks"]) for r in results)
    print(f"\nDone! Saved {len(results)} files ({total_chunks} total segments) to {out_path}")

if __name__ == "__main__":
    main()