import json
import os
import pickle
import random
import re

import numpy as np
from config import START_TOKEN, END_TOKEN, SEED

random.seed(SEED)
np.random.seed(SEED)

_CLEAN_RE = re.compile(r"[^a-zA-Z0-9\s]")


def clean_caption(text: str) -> str:
    """Lowercase, remove punctuation-like chars, collapse spaces."""
    text = text.lower().strip()
    text = _CLEAN_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def add_tokens(text: str) -> str:
    """Add start/end tokens to a caption string."""
    return f"{START_TOKEN} {text} {END_TOKEN}"


def save_tokenizer(tok, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(tok, f)


def load_tokenizer(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
