import os
import math
import random
import time
from collections import defaultdict
import pandas as pd
import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from parler_tts import ParlerTTSForConditionalGeneration, build_delay_pattern_mask

os.environ["USE_TF"] = "0"

MODEL_ID = "ai4bharat/indic-parler-tts"
META_CSV = "dataset/finetune_metadata.csv"
SAVE_DIR = "model/indic_parler_finetuned"
EPOCHS = 18
LR = 3e-5
GRAD_ACCUM = 4
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_audio_labels(audio_path, model, device):
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    input_values = torch.tensor(audio, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        codes = model.audio_encoder.encode(input_values)["audio_codes"]
    codes = codes.squeeze(0).cpu() if codes.ndim == 4 else codes.cpu()

    num_codebooks = model.decoder.num_codebooks
    bos_id = model.config.decoder_start_token_id
    eos_id = model.config.pad_token_id

    bos_labels = torch.ones((1, num_codebooks, 1), dtype=torch.long) * bos_id
    labels = torch.cat([bos_labels, codes], dim=-1)

    _, delay_pattern_mask = build_delay_pattern_mask(
        labels,
        bos_token_id=bos_id,
        pad_token_id=eos_id,
        max_length=labels.shape[-1] + num_codebooks,
        num_codebooks=num_codebooks,
    )
    labels = torch.where(delay_pattern_mask == -1, eos_id, delay_pattern_mask)
    labels = labels[:, 1:].transpose(0, 1).unsqueeze(0).contiguous()
    return labels


def main():
    set_seed(SEED)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device}...")

    model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

    for param in model.text_encoder.parameters():
        param.requires_grad = False
    for param in model.audio_encoder.parameters():
        param.requires_grad = False

    df = pd.read_csv(META_CSV)
    print(f"Loaded {len(df)} clips from {META_CSV}")

    print("Pre-encoding audio clips with DAC codec...")
    buckets = defaultdict(list)
    for _, row in df.iterrows():
        labels = prepare_audio_labels(row["audio_path"], model, device)
        desc_tok = desc_tokenizer(row["description"], return_tensors="pt")
        prompt_tok = tokenizer(row["text"], return_tensors="pt")
        item = {
            "input_ids": desc_tok.input_ids,
            "attention_mask": desc_tok.attention_mask,
            "prompt_input_ids": prompt_tok.input_ids,
            "prompt_attention_mask": prompt_tok.attention_mask,
            "labels": labels,
        }
        buckets[(row["speaker"], row["language"])].append(item)

    # Stratified train/val split per (speaker, language) bucket
    train_buckets = {}
    val_samples = []
    for key, items in buckets.items():
        random.shuffle(items)
        n_val = max(1, int(0.1 * len(items)))
        val_samples.extend(items[:n_val])
        train_buckets[key] = items[n_val:]

    # Balance training set by oversampling each bucket to target_per_bucket
    target_per_bucket = 40
    train_samples = []
    for key, items in train_buckets.items():
        if not items:
            continue
        repeats = math.ceil(target_per_bucket / len(items))
        balanced = (items * repeats)[:target_per_bucket]
        train_samples.extend(balanced)
        print(f"  Bucket {key}: {len(items)} unique -> {len(balanced)} balanced")

    print(f"Balanced Train: {len(train_samples)} | Val: {len(val_samples)}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    total_steps = math.ceil(len(train_samples) / GRAD_ACCUM) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(10, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    os.makedirs(SAVE_DIR, exist_ok=True)
    best_val_loss = float("inf")

    print(f"\nStarting balanced fine-tuning for {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        random.shuffle(train_samples)
        train_loss = 0.0
        optimizer.zero_grad()

        for step, item in enumerate(train_samples, 1):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    input_ids=item["input_ids"].to(device),
                    attention_mask=item["attention_mask"].to(device),
                    prompt_input_ids=item["prompt_input_ids"].to(device),
                    prompt_attention_mask=item["prompt_attention_mask"].to(device),
                    labels=item["labels"].to(device),
                )
                loss = out.loss / GRAD_ACCUM

            loss.backward()
            train_loss += out.loss.item()

            if step % GRAD_ACCUM == 0 or step == len(train_samples):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_train = train_loss / len(train_samples)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for item in val_samples:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        input_ids=item["input_ids"].to(device),
                        attention_mask=item["attention_mask"].to(device),
                        prompt_input_ids=item["prompt_input_ids"].to(device),
                        prompt_attention_mask=item["prompt_attention_mask"].to(device),
                        labels=item["labels"].to(device),
                    )
                val_loss += out.loss.item()
        avg_val = val_loss / len(val_samples)

        elapsed = time.time() - t0
        tag = ""
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            tag = " [SAVED BEST]"

        print(f"Epoch {epoch}/{EPOCHS} | train_loss: {avg_train:.4f} | val_loss: {avg_val:.4f} | {elapsed:.1f}s{tag}")

    print(f"\nFine-tuning complete! Best val_loss: {best_val_loss:.4f}")
    print(f"Saved improved model to: {SAVE_DIR}")


if __name__ == "__main__":
    main()