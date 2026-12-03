"""Normalize the spelling of categorical columns into new columns (originals are kept)."""
from __future__ import annotations

import pandas as pd

from src.eda.missing import missing_kind

# type_feature: after replacing "_" with " " and lowercasing, these spellings are still
# the same feature written differently. Map each one to a single name.
TYPE_FEATURE_MAP = {
    "comprimento palavras": "comprimento de palavras",
    "comprimento de palavras": "comprimento de palavras",
    "entropia lexical": "entropia lexical",
    "lexical entropy": "entropia lexical",
    "indice legibilidade": "índice de legibilidade",
    "indice de legibilidade": "índice de legibilidade",
    "nivel abstracao": "nível de abstração",
    "nível de abstração": "nível de abstração",
    "nivel formalidade": "nível de formalidade",
    "nível de formalidade": "nível de formalidade",
    "ritmo fluidez": "ritmo e fluidez",
    "ritmo e fluidez": "ritmo e fluidez",
}

# adjective: the same 10 traits translated into each language (checked by id: en-us and
# es-es always agree). Everything is mapped to the Portuguese word.
ADJECTIVE_MAP = {
    "Amigável": "Amigável", "Friendly": "Amigável", "Amistoso": "Amigável",
    "Cooperativo": "Cooperativo", "Cooperative": "Cooperativo",
    "Criativo": "Criativo", "Creative": "Criativo", "Creativa": "Criativo",
    "Extrovertido": "Extrovertido",
    "Generoso": "Generoso", "Generous": "Generoso", "Generosa": "Generoso",
    "Inovador": "Inovador", "Innovative": "Inovador", "Innovador": "Inovador",
    "Intelectual": "Intelectual", "Intellectual": "Intelectual",
    "Organizado": "Organizado", "Organized": "Organizado",
    "Relaxado": "Relaxado", "Relaxed": "Relaxado", "Relajada": "Relaxado",
    "Sistemático": "Sistemático", "Systematic": "Sistemático",
}

# type_question: typos and English/Portuguese mixes of the same 7 types, all to Portuguese.
TYPE_QUESTION_MAP = {
    "simple": "simples",
    "simple com condição": "simples com condição",
    "simple com com condição": "simples com condição",
    "set": "conjunto",
    "comparison": "comparação",
    "comparisson": "comparação",
    "comparrison": "comparação",
    "agregation": "agregação",
    "agregtion": "agregação",
    "multi-hop": "múltiplas etapas",
    "multi_hop": "múltiplas etapas",
    "post_processing": "pós-processamento",
    "post-processing heavy": "pós-processamento",
}


def _filled(s: pd.Series) -> pd.Series:
    """Replace disguised missing values ('', 'nan', 'None', ...) with real NA."""
    return s.where(s.map(missing_kind).isna())


def add_normalized_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the normalized columns added next to the originals.

    New columns: type_feature_name, type_feature_level, adjective_norm, type_question_norm.
    Unmapped values raise, so a new spelling never slips through silently.
    """
    out = df.copy()

    tf = _filled(df["type_feature"]).str.replace("_", " ").str.lower().str.strip()
    parts = tf.str.rsplit(" ", n=1)
    out["type_feature_name"] = _strict_map(parts.str[0], TYPE_FEATURE_MAP)
    out["type_feature_level"] = parts.str[1]

    out["adjective_norm"] = _strict_map(_filled(df["adjective"]), ADJECTIVE_MAP)
    out["type_question_norm"] = _strict_map(_filled(df["type_question"]), TYPE_QUESTION_MAP)
    return out


def _strict_map(s: pd.Series, mapping: dict[str, str]) -> pd.Series:
    unmapped = set(s.dropna()) - set(mapping)
    if unmapped:
        raise ValueError(f"Values without a mapping: {sorted(unmapped)}")
    return s.map(mapping)
