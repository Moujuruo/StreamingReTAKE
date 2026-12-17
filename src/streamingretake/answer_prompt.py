from __future__ import annotations

from typing import Any, Literal

AnswerPromptStyle = Literal["streamingbench_v0"]
DEFAULT_ANSWER_PROMPT_STYLE: AnswerPromptStyle = "streamingbench_v0"
ANSWER_PROMPT_STYLES: tuple[AnswerPromptStyle, ...] = (DEFAULT_ANSWER_PROMPT_STYLE,)


def wrap_qwen_answer_prompt(tokenizer: Any, prompt: str, style: AnswerPromptStyle = DEFAULT_ANSWER_PROMPT_STYLE) -> str:
    """Build the text appended after StreamingReTAKE's rebuilt visual cache."""

    if style != DEFAULT_ANSWER_PROMPT_STYLE:
        raise ValueError(f"unsupported answer prompt style: {style}")
    messages = [
        {
            "role": "system",
            "content": "Answer the user's question using the preceding streamed visual memory.",
        },
        {"role": "user", "content": prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
