"""
Ayur Vani — TTS Engine
Uses ai4bharat/indic-parler-tts for multilingual speech synthesis.
"""

import torch
import numpy as np
import soundfile as sf
import re

SPEAKERS = {
    "English": "Mary",
    "Hindi":   "Divya",
    "Kannada": "Anu",
    "Marathi": "Sunita",
}

SAMPLE_RATE = 44100

def make_description(language):
    speaker = SPEAKERS[language]
    return (
        f"{speaker} speaks at a moderate pace with a calm and clear tone. "
        f"The recording quality is excellent with no background noise."
    )

def speak(text, language, model, tokenizer):
    """Generate speech for a full passage, sentence by sentence with pauses."""
    sentences = re.split(r'(?<=[.!?।])\s+', text.strip())
    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        return np.array([]), SAMPLE_RATE

    description = make_description(language)
    pause = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
    audio_parts = []

    for sent in sentences:
        input_ids = tokenizer(description, return_tensors="pt").input_ids.to(model.device)
        prompt_input_ids = tokenizer(sent, return_tensors="pt").input_ids.to(model.device)

        with torch.no_grad():
            generation = model.generate(
                input_ids=input_ids,
                prompt_input_ids=prompt_input_ids,
            )
        audio_parts.append(generation.cpu().numpy().squeeze().astype(np.float32))
        audio_parts.append(pause)

    full_audio = np.concatenate(audio_parts)
    return full_audio, SAMPLE_RATE