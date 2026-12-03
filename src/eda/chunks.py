"""Inspect the retrieved chunk in ``chunks_big`` and compare it with ``content``."""
from __future__ import annotations

import re

import pandas as pd

BACKSLASH = chr(92)
# Escapes written as literal text, e.g. the 4 characters "\xa0" instead of a non-breaking space.
_HEX_ESCAPE = re.compile(re.escape(BACKSLASH) + r"x([0-9a-fA-F]{2})")
_UNICODE_ESCAPE = re.compile(re.escape(BACKSLASH) + r"u([0-9a-fA-F]{4})")
_CHAR_ESCAPES = {BACKSLASH + "t": " ", BACKSLASH + "n": " ", BACKSLASH + "r": " ",
                 BACKSLASH + '"': '"', BACKSLASH + "'": "'"}
_QUOTES = re.compile("[\"'“”‘’]")


def chunk_text(df: pd.DataFrame) -> pd.Series:
    """Text of the single chunk in each row of ``chunks_big``."""
    return df["chunks_big"].map(lambda chunks: chunks[0]["content"]).rename("chunk_text")


def chunk_score(df: pd.DataFrame) -> pd.Series:
    """``score`` of the single chunk in each row of ``chunks_big``."""
    return df["chunks_big"].map(lambda chunks: chunks[0]["score"]).rename("chunk_score")


def _squash(text: str) -> str:
    """Collapse whitespace and lowercase."""
    return re.sub(r"\s+", " ", text).strip().lower()


def decode_literal_escapes(text: str) -> str:
    """Turn escapes written as text ("\\xa0", "\\u200b", "\\t", '\\"') into the real characters."""
    text = _HEX_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = _UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    for escape, char in _CHAR_ESCAPES.items():
        text = text.replace(escape, char)
    return text


def chunk_in_content_steps(df: pd.DataFrame) -> pd.DataFrame:
    """Is the chunk inside its own ``content``? One boolean column per cleaning step.

    Each step adds to the previous one:
    1. literal: plain substring test;
    2. espaços: whitespace collapsed and lowercased on both sides;
    3. escapes: literal escapes in the chunk decoded;
    4. aspas: all quote styles unified (the content swaps " for ').
    """
    chunk, content = chunk_text(df), df["content"]
    steps = {
        "1_literal": (lambda c: c, lambda t: t),
        "2_espacos": (_squash, _squash),
        "3_escapes": (lambda c: _squash(decode_literal_escapes(c)), _squash),
        "4_aspas": (lambda c: _QUOTES.sub("'", _squash(decode_literal_escapes(c))),
                    lambda t: _QUOTES.sub("'", _squash(t))),
    }
    return pd.DataFrame({
        name: [fc(c) in ft(t) for c, t in zip(chunk, content)]
        for name, (fc, ft) in steps.items()
    }, index=df.index)
