# 🌿 Ayur Vani — Multilingual Panchakarma Text-to-Speech

**Ayur Vani** is a Deep Learning system that converts written **Ayurveda & Panchakarma** patient instructions into natural, live-generated speech across **English, Hindi, Kannada, and Marathi**.

It combines a custom character-level **CNN Script & Language Identifier (`CNN_SLID`)** with a **fine-tuned `ai4bharat/indic-parler-tts`** speech synthesis model, served through a custom **Gradio** web interface.

---

## 🏗️ System Architecture

```text
Input Text ──▶ [ CNN-SLID ] ──▶ Detected Language ──▶ [ Indic Parler-TTS ] ──▶ 44.1 kHz Speech
               (Char CNN)       (EN / HI / KN / MR)   (Fine-tuned / Base)    (Gradio Player)
```

1. **Model 1 — `CNN_SLID` (Trained from Scratch):**
   - Character-level 1D CNN: `Embedding(32) → Conv1d(64, kernel=3) → ReLU → GlobalMaxPool → Dropout(0.3) → Linear(4)`
   - Automatically identifies the script/language of Panchakarma instructions (`MAXLEN = 150`).

2. **Model 2 — `ai4bharat/indic-parler-tts` (Baseline + Fine-Tuned):**
   - **Baseline:** Pretrained voices (`Mary` / `Divya` / `Anu` / `Sunita`).
   - **Fine-Tuned:** Trained on **77 real Panchakarma voice recordings (37.4 min)** segmented into **230 clean 44.1 kHz clips**, unified into two custom voices across all 4 languages:
     - **Female (`Ananya`)**
     - **Male (`Arjun`)**

---

## 📊 Experimental Results

### 1. Language Identification (`CNN_SLID`)
Trained on `dataset/train_final.csv` (137 sentences) and evaluated on `dataset/test_final.csv` (35 held-out sentences):

| Language | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **English** | 1.000 | 1.000 | 1.000 | 12 |
| **Hindi** | 1.000 | 1.000 | 1.000 | 8 |
| **Kannada** | 1.000 | 1.000 | 1.000 | 7 |
| **Marathi** | 1.000 | 1.000 | 1.000 | 8 |
| **Overall Accuracy** | **1.000** | **1.000** | **1.000** | **35** |

### 2. Speech Synthesis Fine-Tuning
- **Dataset preparation:** 77 recordings → silence-split & normalized to 230 clips (`44.1 kHz` mono), transcribed with `openai/whisper-large-v3`, and labeled by vocal pitch ($F_0$).
- **Balanced training:** Stratified 90/10 train/val split with balanced `(speaker, language)` oversampling (`320` balanced train / `21` val), `LR = 3e-5`, cosine schedule, `bfloat16` mixed precision on **NVIDIA RTX 6000 Ada (49 GB)**.
- **Early stopping:** Best checkpoint automatically saved at **Epoch 5/18** (`val_loss = 5.0779`, down from `5.2348` at Epoch 1).

### 3. Speech Intelligibility Benchmark (WER / CER via Whisper `large-v3`)
Evaluated on 40 unseen Panchakarma instructions (10 per language). *Lower is better:*

| Language | Baseline (`WER / CER`) | Fine-Tuned Ananya (`WER / CER`) | Fine-Tuned Arjun (`WER / CER`) |
| :--- | :---: | :---: | :---: |
| **English** | `0.000 / 0.000` | **`0.000 / 0.000`** | `0.088 / 0.027` |
| **Hindi** | `0.431 / 0.151` | **`0.292 / 0.086`** | `0.508 / 0.224` |
| **Kannada** | `0.708 / 0.126` | `0.708 / 0.138` | `0.750 / 0.201` |
| **Marathi** | `0.686 / 0.187` | `0.745 / 0.216` | `1.039 / 0.390` |

> **Highlight:** Fine-tuned **Ananya** matched Baseline on English (`0.000` WER) and **outperformed Baseline on Hindi** (`0.292` vs. `0.431` WER; `0.086` vs. `0.151` CER).

---

## 📁 Project Structure

```text
Ayur_Vani/
├── app/
│   └── gradio_ui.py               # Gradio web UI (auto-detect + Baseline/Fine-tuned switch)
├── dataset/
│   ├── create_dataset.py          # Generates Panchakarma train/test CSVs for CNN-SLID
│   ├── transcribe_recordings.py   # Transcribes raw recordings using Whisper large-v3
│   ├── prepare_clips.py           # Silence-splits & normalizes 44.1 kHz clips + speaker pitch
│   ├── langid_full_data.csv       # Full CNN-SLID dataset
│   ├── train_final.csv            # CNN-SLID training split
│   ├── test_final.csv             # CNN-SLID test split
│   └── finetune_metadata.csv      # 230 fine-tuning clip metadata
├── model/
│   ├── train_cnn_slid.py          # Trains & saves CNN-SLID
│   ├── cnn_slid.pt                # Trained CNN-SLID weights
│   ├── tts_engine.py              # Sentence-level TTS generation helper
│   ├── finetune_parler.py         # Balanced Parler-TTS fine-tuning pipeline
│   ├── evaluate_tts.py            # Automated WER/CER benchmark script
│   └── eval_results.json          # Saved evaluation metrics
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Authenticate with Hugging Face (required for ai4bharat/indic-parler-tts)
huggingface-cli login

# 3. Train CNN-SLID language detector
python3 model/train_cnn_slid.py

# 4. (Optional) Fine-tune Indic Parler-TTS on custom recordings
python3 model/finetune_parler.py

# 5. (Optional) Run WER / CER evaluation
python3 model/evaluate_tts.py

# 6. Launch Gradio Web UI
python3 app/gradio_ui.py
```