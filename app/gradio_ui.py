import os
import sys
import re
import time
import inspect
import tempfile

os.environ["USE_TF"] = "0"

# Allow importing from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import soundfile as sf
import gradio as gr
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

from model.train_cnn_slid import CNN_SLID, encode

# ---------------------------------------------------------
# 1. Load CNN-SLID (Language Detector)
# ---------------------------------------------------------
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Loading models on device: {device}")

ckpt = torch.load("model/cnn_slid.pt", map_location=device, weights_only=False)
stoi = ckpt["stoi"]
langs = ckpt["langs"]
MAXLEN = ckpt["maxlen"]

slid_net = CNN_SLID(len(stoi) + 2, n_classes=len(langs)).to(device)
slid_net.load_state_dict(ckpt["state"])
slid_net.eval()
print("CNN-SLID loaded successfully!")

# ---------------------------------------------------------
# 2. Load Baseline & Fine-tuned Indic Parler-TTS
# ---------------------------------------------------------
BASE_MODEL_ID = "ai4bharat/indic-parler-tts"
FINETUNED_DIR = "model/indic_parler_finetuned"

dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

print("Loading Baseline Indic Parler-TTS...")
base_model = ParlerTTSForConditionalGeneration.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype).to(device)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
description_tokenizer = AutoTokenizer.from_pretrained(base_model.config.text_encoder._name_or_path)

if os.path.exists(FINETUNED_DIR):
    print(f"Loading Fine-tuned model from {FINETUNED_DIR}...")
    ft_model = ParlerTTSForConditionalGeneration.from_pretrained(FINETUNED_DIR, torch_dtype=dtype).to(device)
    print("Both Baseline and Fine-tuned models loaded successfully!")
else:
    ft_model = None
    print("Fine-tuned model not found; using Baseline only.")

BASE_SPEAKERS = {
    "english": "Mary",
    "hindi": "Divya",
    "kannada": "Anu",
    "marathi": "Sunita",
}

FT_SPEAKERS = {
    "Female (Ananya)": "Ananya",
    "Male (Arjun)": "Arjun",
}

def detect_language(text):
    x = torch.tensor([encode(text, stoi, MAXLEN)]).to(device)
    with torch.no_grad():
        probs = torch.softmax(slid_net(x), dim=1)[0]
    i = int(probs.argmax())
    return langs[i], float(probs[i])

def make_description(speaker):
    return (
        f"{speaker} speaks in a clear, natural and calm voice at a moderate speed "
        "and moderate pitch. The recording is of very high quality, "
        "with the speaker's voice sounding clear and very close up."
    )

def split_sentences(text):
    parts = re.split(r'(?<=[.!?।])\s+|\n+', text.strip())
    return [p.strip() for p in parts if p.strip()]

# ---------------------------------------------------------
# 3. Gradio UI
# ---------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&family=Noto+Sans+Devanagari&family=Noto+Sans+Kannada&display=swap');

:root {
    --forest: #0f3d2e;
    --forest-light: #1b5e42;
    --sage: #8fc1a9;
    --sage-light: #e8f3ec;
    --gold: #d4af37;
    --warm-white: #faf9f6;
    --text-dark: #152a21;
    --shadow: 0 8px 24px rgba(15,61,46,0.12);
}

body, .gradio-container {
    background: linear-gradient(160deg, var(--warm-white) 0%, var(--sage-light) 100%) !important;
    font-family: 'Poppins', 'Noto Sans Devanagari', 'Noto Sans Kannada', sans-serif !important;
}

#header-box {
    background: linear-gradient(120deg, var(--forest) 0%, var(--forest-light) 55%, #2d7a57 100%);
    border-radius: 24px;
    padding: 36px 40px;
    color: white;
    margin-bottom: 22px;
    box-shadow: var(--shadow);
    position: relative;
    overflow: hidden;
}
#header-box::after {
    content: "🌿";
    position: absolute;
    right: 24px;
    top: 50%;
    transform: translateY(-50%) rotate(-10deg);
    font-size: 5.5em;
    opacity: 0.12;
}
#header-box h1 {
    margin: 0;
    font-size: 2.3em;
    font-weight: 700;
    letter-spacing: 0.5px;
}
#header-box p {
    margin: 6px 0 0;
    opacity: 0.88;
    font-size: 1.05em;
}
#header-box .badges { margin-top: 14px; }
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 20px;
    padding: 4px 14px;
    margin-right: 8px;
    font-size: 0.85em;
    backdrop-filter: blur(4px);
}

.card {
    background: white;
    border-radius: 20px;
    padding: 22px;
    box-shadow: var(--shadow);
    border: 1px solid rgba(143,193,169,0.25);
}

textarea, .gr-box, .gr-form { border-radius: 16px !important; }
textarea {
    border: 1.5px solid var(--sage) !important;
    font-size: 1.05em !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
textarea:focus {
    border-color: var(--forest-light) !important;
    box-shadow: 0 0 0 3px rgba(143,193,169,0.35) !important;
}

button.primary {
    background: linear-gradient(135deg, var(--forest), var(--forest-light)) !important;
    border-radius: 14px !important;
    border: none !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
button.primary:hover { transform: translateY(-2px) scale(1.01); box-shadow: 0 10px 22px rgba(15,61,46,0.3); }
button.primary:active { transform: translateY(0) scale(0.99); }

.sample-btn button {
    border-radius: 999px !important;
    border: 1.5px solid var(--sage) !important;
    background: white !important;
    color: var(--forest) !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
}
.sample-btn button:hover {
    background: var(--sage-light) !important;
    border-color: var(--forest-light) !important;
    transform: translateY(-1px);
}

.detect-pill {
    display: inline-block;
    background: var(--sage-light);
    color: var(--forest);
    border-radius: 999px;
    padding: 6px 16px;
    font-weight: 600;
    font-size: 0.92em;
    border: 1px solid rgba(143,193,169,0.5);
}

.status-ok {
    background: linear-gradient(120deg, #e8f3ec, #d8ebe0);
    border-left: 4px solid var(--forest-light);
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 0.95em;
    line-height: 1.6;
}
.status-err {
    background: #fdecec;
    border-left: 4px solid #d64545;
    border-radius: 12px;
    padding: 14px 18px;
}

.recent-card {
    background: white;
    border: 1px solid rgba(143,193,169,0.4);
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 10px;
    transition: box-shadow 0.15s ease, transform 0.15s ease;
}
.recent-card:hover { box-shadow: var(--shadow); transform: translateY(-1px); }
.recent-lang {
    display: inline-block;
    background: var(--forest);
    color: white;
    border-radius: 999px;
    padding: 2px 12px;
    font-size: 0.78em;
    margin-right: 8px;
    font-weight: 600;
}

@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
}
"""

SAMPLES = {
    "English": "Please drink warm water and take rest after the treatment.",
    "Hindi": "सुबह स्नेहपान से पहले शौच करके आना चाहिए।",
    "Kannada": "ಬಿಸಿ ನೀರಿನಿಂದ ಸ್ನಾನ ಮಾಡಿ.",
    "Marathi": "गरम पाण्याने आंघोळ करा.",
}
LANG_DISPLAY = {"english": "English", "hindi": "Hindi", "kannada": "Kannada", "marathi": "Marathi"}
DISPLAY_LANG = {v: k for k, v in LANG_DISPLAY.items()}

recent_history = []

def on_text_change(text):
    n = len(text or "")
    if not text or not text.strip():
        return f"{n} characters", "Type something to detect language", gr.update(visible=False)
    lang, conf = detect_language(text)
    pill = f'<span class="detect-pill">🔍 Detected: {LANG_DISPLAY[lang]} · {conf:.0%} confidence</span>'
    return f"{n} characters", pill, gr.update(visible=True, value=LANG_DISPLAY[lang])

def do_generate(text, model_choice, voice_choice, manual_on, lang_override):
    text = (text or "").strip()
    if not text:
        return None, '<div class="status-err">⚠️ Please enter some text first.</div>', ""

    if manual_on and lang_override:
        lang_key = DISPLAY_LANG[lang_override]
        _, conf = detect_language(text)
    else:
        lang_key, conf = detect_language(text)

    if model_choice == "Fine-tuned (Our Voices)" and ft_model is not None:
        active_model = ft_model
        speaker = FT_SPEAKERS[voice_choice]
        model_tag = "Fine-tuned"
    else:
        active_model = base_model
        speaker = BASE_SPEAKERS[lang_key]
        model_tag = "Baseline"

    sentences = split_sentences(text)
    desc_inputs = description_tokenizer(make_description(speaker), return_tensors="pt").to(device)
    sr = active_model.config.sampling_rate
    pieces = []
    t0 = time.time()
    for s in sentences:
        p = tokenizer(s, return_tensors="pt").to(device)
        torch.manual_seed(0)
        gen = active_model.generate(
            input_ids=desc_inputs.input_ids,
            attention_mask=desc_inputs.attention_mask,
            prompt_input_ids=p.input_ids,
            prompt_attention_mask=p.attention_mask,
            max_new_tokens=2000,
        )
        pieces.append(gen.float().cpu().numpy().squeeze())
        pieces.append(np.zeros(int(0.4 * sr), dtype=np.float32))
        del gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    audio = np.concatenate(pieces)
    took = time.time() - t0

    path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir="/tmp").name
    sf.write(path, audio, sr)

    info = (
        f'<div class="status-ok">✅ <b>{LANG_DISPLAY[lang_key]}</b> · Model: <b>{model_tag}</b> · Voice: <b>{speaker}</b> '
        f'({conf:.0%} detection confidence)<br>'
        f'⏱️ Duration: {len(audio)/sr:.1f}s &nbsp;|&nbsp; Generated in {took:.1f}s</div>'
    )

    recent_history.insert(0, {"text": text[:55], "lang": f"{LANG_DISPLAY[lang_key]} ({speaker})"})
    recent_html = "".join(
        f'<div class="recent-card"><span class="recent-lang">{h["lang"]}</span>{h["text"]}...</div>'
        for h in recent_history[:5]
    ) or '<p style="opacity:0.5;">No generations yet.</p>'

    return path, info, recent_html

blocks_params = inspect.signature(gr.Blocks.__init__).parameters
blocks_kwargs = {"title": "Ayur Vani"}
launch_kwargs = {"share": True}

if "css" in blocks_params:
    blocks_kwargs["css"] = CUSTOM_CSS
    blocks_kwargs["theme"] = gr.themes.Soft()
else:
    launch_kwargs["css"] = CUSTOM_CSS
    launch_kwargs["theme"] = gr.themes.Soft()

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML("""
    <div id="header-box">
      <h1>🌿 Ayur Vani</h1>
      <p>Multilingual Ayurveda & Panchakarma Text-to-Speech</p>
      <div class="badges">
        <span class="badge">English</span><span class="badge">हिंदी</span>
        <span class="badge">ಕನ್ನಡ</span><span class="badge">मराठी</span>
        <span class="badge">⚡ Live AI-generated speech</span>
      </div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1, elem_classes="card"):
            gr.Markdown("**✨ Try a sample**")
            with gr.Row(elem_classes="sample-btn"):
                btn_en = gr.Button("English")
                btn_hi = gr.Button("Hindi")
                btn_kn = gr.Button("Kannada")
                btn_mr = gr.Button("Marathi")

            text_box = gr.Textbox(
                label="Enter your text",
                lines=6,
                placeholder="Type or paste Panchakarma instructions here..."
            )
            char_count = gr.Markdown("0 characters")
            detect_label = gr.HTML("Type something to detect language")

            with gr.Row():
                model_choice = gr.Radio(
                    choices=["Fine-tuned (Our Voices)", "Baseline (Pretrained)"],
                    value="Fine-tuned (Our Voices)" if ft_model is not None else "Baseline (Pretrained)",
                    label="Model",
                )
                voice_choice = gr.Radio(
                    choices=["Female (Ananya)", "Male (Arjun)"],
                    value="Female (Ananya)",
                    label="Fine-tuned Voice",
                    visible=(ft_model is not None),
                )

            manual_toggle = gr.Checkbox(label="Manually choose language instead of auto-detect", value=False)
            lang_override = gr.Dropdown(choices=list(LANG_DISPLAY.values()), label="Language", visible=False)

            with gr.Row():
                clear_btn = gr.Button("🗑 Clear", size="sm")
                generate_btn = gr.Button("🔊 Generate Audio", variant="primary")

        with gr.Column(scale=1, elem_classes="card"):
            gr.Markdown("### 🎧 Generated Speech")
            audio_out = gr.Audio(label=None, type="filepath")
            info_out = gr.HTML("")
            gr.Markdown("### 🕘 Recent generations")
            recent_out = gr.HTML('<p style="opacity:0.5;">No generations yet.</p>')

    model_choice.change(
        lambda m: gr.update(visible=(m == "Fine-tuned (Our Voices)")),
        inputs=model_choice,
        outputs=voice_choice,
    )
    manual_toggle.change(lambda on: gr.update(visible=on), inputs=manual_toggle, outputs=lang_override)
    text_box.change(on_text_change, inputs=text_box, outputs=[char_count, detect_label, lang_override])
    clear_btn.click(lambda: "", outputs=text_box)
    generate_btn.click(
        do_generate,
        inputs=[text_box, model_choice, voice_choice, manual_toggle, lang_override],
        outputs=[audio_out, info_out, recent_out]
    )

    btn_en.click(lambda: SAMPLES["English"], outputs=text_box)
    btn_hi.click(lambda: SAMPLES["Hindi"], outputs=text_box)
    btn_kn.click(lambda: SAMPLES["Kannada"], outputs=text_box)
    btn_mr.click(lambda: SAMPLES["Marathi"], outputs=text_box)

demo.launch(**launch_kwargs)