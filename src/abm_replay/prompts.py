from abm_replay.ashery_prompt import ANSWER_PREFIX


def wrap(chat: bool, tokenizer, system: str, user: str) -> str:
    """The text a checkpoint is scored on, ending where the answer value starts.

    Chat checkpoints get their own chat template with a system and a user message;
    base checkpoints get the same two texts as plain lines.
    """
    if chat:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return (
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            + ANSWER_PREFIX
        )
    return f"{system}\n{user}\n{ANSWER_PREFIX}"
