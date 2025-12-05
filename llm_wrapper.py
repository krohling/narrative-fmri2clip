from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

SYSTEM_PROMPT = """You rewrite short, noisy speech transcripts into concise image captions
for a text-to-image model.

Rules:
- Focus ONLY on concrete visual content explicitly mentioned: people, objects, places, actions.
- Do NOT invent new locations, objects, or relationships that are not in the text.
- Output EXACTLY ONE sentence, in plain English, no more than 20 words.
- Do NOT add bullet points, numbering, or any extra explanation.
- Do NOT start with phrases like "like this:" or "Image prompt:"."""

def load_llm(device="cuda"):
    model_name = "microsoft/Phi-3-mini-4k-instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map={"": device}
    ).eval()

    return tokenizer, model


def rewrite_to_prompt(tokenizer, model, text) -> str:
    """
    Accepts either a single transcript string or a sequence of strings.
    Returns a single prompt (str) if input was str, else a list[str].
    """
    if isinstance(text, str):
        texts = [text]
        single = True
    else:
        texts = list(text)
        single = False


    conversations = []
    for t in texts:
        conversations.append(
            [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                { 'role': 'user', 'content': f"""Transcript:<br>
{t}


Image Caption:<br>
"""}
            ]
        )

    # Tokenize each conversation separately
    encoded = [
        tokenizer.apply_chat_template(conv, return_tensors="pt")
        for conv in conversations
    ]

    # Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Pad to batch
    import torch
    batch_ids = torch.nn.utils.rnn.pad_sequence(
        [e.squeeze(0) for e in encoded],
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    ).to(model.device)
    attention_mask = (batch_ids != tokenizer.pad_token_id)

    with torch.no_grad():
        out = model.generate(
            batch_ids,
            attention_mask=attention_mask,
            max_new_tokens=64,
            temperature=0.1
        )

    # Decode each sequence
    prompts = []
    for i in range(out.size(0)):
        full = tokenizer.decode(out[i], skip_special_tokens=True)
        full = full.replace("arters", "").replace("like this:", "")
        prompt = full.split("<br>")[-1].strip().lower()
        if '\n' in prompt:
            prompt = prompt.split('\n')[0].strip()
        
        if len(prompt) > 10:
            prompts.append(prompt)
        else:
            prompts.append(texts[i])

    return prompts[0] if single else prompts
