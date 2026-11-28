import os
import json
import torch
import numpy as np
import jiwer
from transformers import AutoTokenizer, pipeline
from parler_tts import ParlerTTSForConditionalGeneration

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

BASE_ID = "ai4bharat/indic-parler-tts"
FT_DIR = "model/indic_parler_finetuned"

TEST_SENTENCES = {
    "English": [
        "Drink warm water after the treatment.",
        "Avoid cold food and cold drinks today.",
        "Take rest and do not exercise.",
        "Eat light and freshly cooked food.",
        "Do not sleep during the day.",
        "Take the medicine on an empty stomach in the morning.",
        "Avoid exposure to cold wind after the procedure.",
        "Follow the diet advised by your doctor.",
        "Do not hold natural urges.",
        "Stay calm and avoid stress during treatment.",
    ],
    "Hindi": [
        "उपचार के बाद गुनगुना पानी पिएं।",
        "आज ठंडा खाना और ठंडे पेय से बचें।",
        "आराम करें और व्यायाम न करें।",
        "हल्का और ताज़ा पका हुआ भोजन करें।",
        "दिन में न सोएं।",
        "सुबह खाली पेट दवा लें।",
        "प्रक्रिया के बाद ठंडी हवा से बचें।",
        "डॉक्टर द्वारा बताए गए आहार का पालन करें।",
        "प्राकृतिक वेगों को न रोकें।",
        "उपचार के दौरान शांत रहें और तनाव से बचें।",
    ],
    "Kannada": [
        "ಚಿಕಿತ್ಸೆಯ ನಂತರ ಉಗುರುಬೆಚ್ಚಗಿನ ನೀರನ್ನು ಕುಡಿಯಿರಿ.",
        "ಇಂದು ತಣ್ಣನೆಯ ಆಹಾರ ಮತ್ತು ತಣ್ಣನೆಯ ಪಾನೀಯಗಳನ್ನು ತಪ್ಪಿಸಿ.",
        "ವಿಶ್ರಾಂತಿ ಪಡೆಯಿರಿ ಮತ್ತು ವ್ಯಾಯಾಮ ಮಾಡಬೇಡಿ.",
        "ಹಗುರವಾದ ಮತ್ತು ತಾಜಾ ಬೇಯಿಸಿದ ಆಹಾರವನ್ನು ಸೇವಿಸಿ.",
        "ಹಗಲಿನಲ್ಲಿ ಮಲಗಬೇಡಿ.",
        "ಬೆಳಿಗ್ಗೆ ಖಾಲಿ ಹೊಟ್ಟೆಯಲ್ಲಿ ಔಷಧಿ ತೆಗೆದುಕೊಳ್ಳಿ.",
        "ಪ್ರಕ್ರಿಯೆಯ ನಂತರ ತಣ್ಣನೆಯ ಗಾಳಿಯಿಂದ ದೂರವಿರಿ.",
        "ವೈದ್ಯರು ಹೇಳಿದ ಆಹಾರಕ್ರಮವನ್ನು ಪಾಲಿಸಿ.",
        "ಸಹಜ ವೇಗಗಳನ್ನು ತಡೆಯಬೇಡಿ.",
        "ಚಿಕಿತ್ಸೆಯ ಸಮಯದಲ್ಲಿ ಶಾಂತವಾಗಿರಿ ಮತ್ತು ಒತ್ತಡವನ್ನು ತಪ್ಪಿಸಿ.",
    ],
    "Marathi": [
        "उपचारानंतर कोमट पाणी प्या.",
        "आज थंड अन्न आणि थंड पेये टाळा.",
        "विश्रांती घ्या आणि व्यायाम करू नका.",
        "हलके आणि ताजे शिजवलेले अन्न खा.",
        "दिवसा झोपू नका.",
        "सकाळी रिकाम्या पोटी औषध घ्या.",
        "प्रक्रियेनंतर थंड वाऱ्यापासून दूर राहा.",
        "डॉक्टरांनी सांगितलेल्या आहाराचे पालन करा.",
        "नैसर्गिक वेग रोखू नका.",
        "उपचारादरम्यान शांत राहा आणि ताण टाळा.",
    ],
}

BASE_SPEAKERS = {"English": "Mary", "Hindi": "Divya", "Kannada": "Anu", "Marathi": "Sunita"}


def make_desc(speaker):
    return (
        f"{speaker} speaks in a clear, natural and calm voice at a moderate speed "
        "and moderate pitch. The recording is of very high quality, "
        "with the speaker's voice sounding clear and very close up."
    )


def eval_model(tts_model, tokenizer, desc_tokenizer, asr, speaker_map, device, label):
    sr = tts_model.config.sampling_rate
    results = {}
    print(f"\n=== Evaluating {label} ===")
    for lang, sentences in TEST_SENTENCES.items():
        speaker = speaker_map[lang] if isinstance(speaker_map, dict) else speaker_map
        desc = make_desc(speaker)
        desc_inputs = desc_tokenizer(desc, return_tensors="pt").to(device)
        refs, hyps = [], []
        for sent in sentences:
            p = tokenizer(sent, return_tensors="pt").to(device)
            torch.manual_seed(0)
            with torch.no_grad():
                gen = tts_model.generate(
                    input_ids=desc_inputs.input_ids,
                    attention_mask=desc_inputs.attention_mask,
                    prompt_input_ids=p.input_ids,
                    prompt_attention_mask=p.attention_mask,
                    max_new_tokens=1500,
                )
            audio = gen.float().cpu().numpy().squeeze()
            out = asr(
                {"raw": audio.astype(np.float32), "sampling_rate": sr},
                generate_kwargs={"language": lang.lower()},
            )
            refs.append(sent)
            hyps.append(out["text"].strip())

        wer = round(jiwer.wer(refs, hyps), 3)
        cer = round(jiwer.cer(refs, hyps), 3)
        results[lang] = {"wer": wer, "cer": cer}
        print(f"  {lang:8s} ({speaker}): WER={wer:.3f} | CER={cer:.3f}")
    return results


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("Loading Whisper large-v3 for evaluation...")
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-large-v3",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device=device,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_ID)
    base_model = ParlerTTSForConditionalGeneration.from_pretrained(BASE_ID, torch_dtype=dtype).to(device)
    desc_tokenizer = AutoTokenizer.from_pretrained(base_model.config.text_encoder._name_or_path)

    base_res = eval_model(base_model, tokenizer, desc_tokenizer, asr, BASE_SPEAKERS, device, "Baseline (Pretrained)")
    del base_model
    torch.cuda.empty_cache()

    ft_model = ParlerTTSForConditionalGeneration.from_pretrained(FT_DIR, torch_dtype=dtype).to(device)
    ananya_res = eval_model(ft_model, tokenizer, desc_tokenizer, asr, "Ananya", device, "Fine-tuned (Ananya - Female)")
    arjun_res = eval_model(ft_model, tokenizer, desc_tokenizer, asr, "Arjun", device, "Fine-tuned (Arjun - Male)")

    summary = {"Baseline": base_res, "Ananya": ananya_res, "Arjun": arjun_res}
    with open("model/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL SUMMARY (WER / CER — lower is better) ===")
    for lang in TEST_SENTENCES:
        b = base_res[lang]
        an = ananya_res[lang]
        ar = arjun_res[lang]
        print(f"{lang:8s} | Base: {b['wer']:.3f}/{b['cer']:.3f} | Ananya: {an['wer']:.3f}/{an['cer']:.3f} | Arjun: {ar['wer']:.3f}/{ar['cer']:.3f}")


if __name__ == "__main__":
    main()