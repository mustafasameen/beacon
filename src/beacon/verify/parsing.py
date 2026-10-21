"""Reading the one JSON object a model was asked to answer with."""

from __future__ import annotations

import json
from typing import Any


def parse_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in ``text``, or ``None`` when there is none.

    Models wrap an answer in a code fence or put a sentence before it often enough that
    requiring the bare object would discard answers that are plainly there. The first position
    that decodes as an object wins; nothing is repaired or guessed.
    """
    decoder = json.JSONDecoder()
    for start, character in enumerate(text or ""):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None
