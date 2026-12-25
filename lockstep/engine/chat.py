CHAT_DATE = "02 Nov 2026"


def private_tokens(tokenizer, prompt, generation=True, role="user"):
    system = {"role": "system", "content": "LOCKSTEP_TEMPLATE_SENTINEL"}
    options = dict(tokenize=True, enable_thinking=False, date_string=CHAT_DATE)
    prefix = tokenizer.apply_chat_template([system], add_generation_prompt=False, **options)
    whole = tokenizer.apply_chat_template(
        [system, {"role": role, "content": prompt}], add_generation_prompt=generation, **options
    )
    if whole[: len(prefix)] != prefix:
        raise ValueError("Chat template does not preserve the completed system prefix")
    return whole[len(prefix) :]
