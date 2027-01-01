#!/usr/bin/env python3
"""Introduction to NLP
"""

import re
import emoji


_DATASET_PLACEHOLDER_MAP = {
    "<#>": "<NUM>",
    "<decimal>": "<NUM>",
    "<time>": "<TIME>",
    "<url>": "<URL>",
    "<email>": "<EMAIL>",
}



def normalize_unicode_punct(text):
    """Replace curly quotes, dashes, ellipses, etc. with ASCII equivalents."""
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    return text.replace("\u2026", "...")



def clean_text(text, replace_num=True, replace_url=True,
               emoji_action="replace"):
    """Clean an SMS message and return the normalized text."""
    if text is None:
        return ""

    text = text.lower().strip()

    for placeholder, replacement in _DATASET_PLACEHOLDER_MAP.items():
        text = text.replace(placeholder, replacement)

    text = normalize_unicode_punct(text)

    if replace_url:
        text = re.sub(r"https?://\S+|www\.\S+", "<URL>", text)

    if replace_num:
        text = re.sub(r"\+?\d[\d\s\-]{6,}\d", "<NUM>", text)
        number_pattern = (
            r"(?:\u00A3|\$|\u20AC)\d+(?:[.,]\d+)*"
            r"|(?<!<)\b\d+(?:[.,]\d+)*\b"
        )
        text = re.sub(number_pattern, "<NUM>", text)

    if emoji_action == "replace":
        text = emoji.replace_emoji(text, replace="<EMO>")
    elif emoji_action == "remove":
        text = emoji.replace_emoji(text, replace=" ")

    text = re.sub(r"([!?])\1+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()
