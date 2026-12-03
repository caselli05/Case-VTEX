"""Sentence-BERT signals for section 7 of the EDA (trivia detection, grounding, class baselines).

The embeddings take ~30 min on CPU, so ``semantic_signals`` caches its result in
``data/semantic_signals.parquet`` and reads it back on later runs.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.config import DATA_DIR, HF_CACHE_DIR

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"  # pt, en and es
SIGNALS_PATH = DATA_DIR / "semantic_signals.parquet"
PASSAGE_CHARS = 400  # the model reads ~128 tokens, roughly 400-500 characters

# Hand-written examples of each kind of question, written before looking at the scores.
COMMERCE_PROTOTYPES = [
    "Qual o prazo de entrega do meu pedido?", "Como faço para trocar um produto?",
    "Quais formas de pagamento vocês aceitam?", "Posso parcelar no cartão?",
    "Como rastrear minha encomenda?", "Qual o valor do frete?", "Quero cancelar minha compra",
    "Qual a política de devolução?", "Vocês têm loja física?", "Qual o telefone do SAC?",
    "O produto está disponível em estoque?", "Como altero meu endereço de entrega?",
    "Meu pedido chegou com defeito, o que faço?", "Tem cupom de desconto?",
    "Qual a garantia do produto?", "Como recuperar minha senha no site?",
]
TRIVIA_PROTOTYPES = [
    "Qual é a capital da França?", "Quantos Oscars Meryl Streep ganhou?", "Quem fundou a Microsoft?",
    "Quais são os oceanos do mundo?", "Quem é mais famoso, Adele ou Beyoncé?",
    "Quantos anos Kennedy presidiu?", "Onde ficam as pirâmides de Gizé?",
    "Quem dirigiu o filme Titanic?", "Quantos prêmios Grammy Taylor Swift tem?",
    "Quais são os continentes do planeta?", "Quem foi o primeiro presidente do Brasil?",
    "Qual a altura do Burj Khalifa?", "Quantos planetas existem no sistema solar?",
    "Quem escreveu Dom Casmurro?", "Quantos países existem na América do Sul?", "Qual a idade do Messi?",
]


def content_passages(text: str, size: int = PASSAGE_CHARS) -> list[str]:
    """Split a content into passages of up to ~``size`` characters, cutting at lines and sentences."""
    parts = [p.strip() for p in re.split(r"\n+|(?<=[.!?])\s+", text) if p.strip()]
    out, cur = [], ""
    for p in parts:
        if len(cur) + len(p) > size and cur:
            out.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        out.append(cur)
    return out or [text[:size]]


def _compute(df: pd.DataFrame) -> pd.DataFrame:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, cache_folder=str(HF_CACHE_DIR / "models"))

    def enc(texts):
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=True)

    q = enc(df["question"])
    out = pd.DataFrame({"id": df["id"], "language": df["language"],
                        "data_category": df["data_category"]}, index=df.index)
    out["sim_commerce"] = (q @ enc(COMMERCE_PROTOTYPES).T).max(axis=1)
    out["sim_trivia"] = (q @ enc(TRIVIA_PROTOTYPES).T).max(axis=1)
    out["proto_score"] = out["sim_commerce"] - out["sim_trivia"]  # > 0: closer to commerce

    # Grounding: best cosine between the question and the passages of its own content.
    docs = df["content"].unique()
    passages = {d: content_passages(d) for d in docs}
    emb = enc([p for d in docs for p in passages[d]])
    start, k = {}, 0
    for d in docs:
        start[d] = (k, k + len(passages[d]))
        k += len(passages[d])
    grounding, best_passage = [], []
    for qq, d in zip(q, df["content"]):
        a, b = start[d]
        sims = emb[a:b] @ qq
        j = int(sims.argmax())
        grounding.append(float(sims[j]))
        best_passage.append(passages[d][j])
    out["grounding"] = grounding
    out["best_passage"] = best_passage

    # Classes: SBERT question -> class, and the "odd one out" class (ignores the question).
    names = sorted({c["class"] for cl in df["classes"] for c in cl})
    name_emb = dict(zip(names, enc(names)))
    rows = []
    for qq, classes, chosen in zip(q, df["classes"], df["chosen_class_id"]):
        E = np.stack([name_emb[c["class"]] for c in classes])
        ids = [c["id"] for c in classes]
        to_question = E @ qq
        between = E @ E.T
        np.fill_diagonal(between, np.nan)
        odd = int(np.nanargmin(np.nanmean(between, axis=1))) if len(classes) > 2 else 0
        label = ids.index(chosen) if chosen in ids else None
        rows.append({
            "sbert_pred": ids[int(to_question.argmax())],
            "odd_pred": ids[odd],
            "best_class_sim": float(to_question.max()),
            "label_sim": float(to_question[label]) if label is not None else np.nan,
        })
    return out.join(pd.DataFrame(rows, index=df.index))


def semantic_signals(df: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """One row per row of ``df`` with the SBERT signals (read from the cache when it exists).

    proto_score     max similarity to the commerce prototypes minus to the trivia prototypes
    grounding       max similarity between the question and a passage of its own content
    best_passage    that passage
    sbert_pred      class whose name is closest to the question
    odd_pred        class least similar to the other classes of the list (question not used)
    best_class_sim  similarity of the question to sbert_pred; label_sim: to the labeled class
    """
    if SIGNALS_PATH.exists() and not force:
        cached = pd.read_parquet(SIGNALS_PATH)
        if cached.index.equals(df.index) and (cached["id"] == df["id"]).all():
            return cached
    signals = _compute(df)
    signals.to_parquet(SIGNALS_PATH)
    return signals


def auc(y_true: pd.Series, score: pd.Series) -> float:
    """ROC AUC: chance that a random positive gets a higher score than a random negative."""
    y = np.asarray(y_true, dtype=bool)
    ranks = rankdata(np.asarray(score, dtype=float))
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
