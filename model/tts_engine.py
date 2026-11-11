
import numpy as np
import torch

SPEAKERS = {
    "english": "Mary",
    "hindi": "Divya",
    "kannada": "Anu",
    "marathi": "Sunita",
}

def make_description(speaker):
    return (
        f"{speaker} speaks in a clear, natural and calm voice at a moderate speed "
        "and moderate pitch. The recording is of very high quality, "
        "with the speaker's voice sounding clear and very close up."
    )

def speak(language, sentences, model, tokenizer, description_tokenizer, device,
          pause_seconds=0.5, max_new_tokens=2000):
    """Turn a list of sentences into one audio array. Returns (audio, sampling_rate)."""
    speaker = SPEAKERS[language.lower()]
    sampling_rate = model.config.sampling_rate
    pause = np.zeros(int(pause_seconds * sampling_rate), dtype=np.float32)

    description_inputs = description_tokenizer(
        make_description(speaker), return_tensors="pt"
    ).to(device)

    pieces = []
    for sentence in sentences:
        prompt_inputs = tokenizer(sentence, return_tensors="pt").to(device)
        torch.manual_seed(0)
        generation = model.generate(
            input_ids=description_inputs.input_ids,
            attention_mask=description_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
            max_new_tokens=max_new_tokens,
        )
        pieces.append(generation.cpu().numpy().squeeze().astype(np.float32))
        pieces.append(pause)
        del generation
        torch.cuda.empty_cache()

    return np.concatenate(pieces), sampling_rate
