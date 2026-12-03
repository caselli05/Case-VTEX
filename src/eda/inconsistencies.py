"""Duplicates, label consistency, label noise and the classes lists for section 6 of the EDA."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

# Very frequent question words that carry no topic (accents already stripped).
STOPWORDS = {
    "qual", "quais", "quem", "como", "onde", "quando", "quanto", "quantos", "quantas",
    "para", "pelo", "pela", "voce", "voces", "isso", "esse", "essa", "este", "esta",
    "sobre", "mais", "sao", "com", "sem", "que", "uma", "umas", "uns", "dos", "das",
    "nos", "nas", "foi", "ser",
}

# Encoding errors (UTF-8 read as another charset), e.g. "Voc√™" instead of "Você".
MOJIBAKE = re.compile(r"√|Ã[\u0080-¿]|Â[\u0080-¿ ]|â€")

# Fixed 9-class menu of a real assistant, appended to many class lists (pt-br names).
FIXED_MENU = {
    "Compras de Produtos", "Cumprimento", "Configurar comunicações", "Despedida", "SAC/Fale conosco",
    "Indique e Ganhe", "Troca e Devolução", "Status do Pedido", "Voltar ao Menu",
}

# --- Manual audits (pt-br) -------------------------------------------------------------
# Reviewed by reading each row; the audited population is defined by the function named
# in each comment, so the audit can be re-checked. Labels are the same for an id in all
# 3 languages (checked in 6.2), so a verdict holds for the id.

# Population: classification rows whose label name shares no word with the question
# (``classification_labels(...)["label_coverage"] == 0``). These ids have a label that
# has nothing to do with the question; the other ids in the population are synonyms
# (e.g. "Quantos Grammys Beyoncé ganhou?" -> "premiações artísticas de celebridades").
CLASSIFICATION_WRONG_IDS = {
    "940", "948", "980", "1022", "1023", "1024", "1033", "1054", "1055", "1073",
    "1085", "1095", "1096", "1108", "1113", "1135", "1141",
}

# Population: refusal_input rows where >= 80% of the question's words appear in its
# content (``question_in_content(...) >= 0.8``). These ids are answered by the content,
# so the expected behavior should be to answer, not to refuse.
REFUSAL_ANSWERABLE_IDS = {"660", "690", "742", "752", "755", "836"}
REFUSAL_DOUBTFUL_IDS = {"644"}  # the content explains how the tracking code is sent, not the code


def tokens(text: str) -> set[str]:
    """Topic words of ``text``: lowercase, no accents, >= 4 letters, cut to 5 chars (crude stem)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return {t[:5] for t in re.findall(r"[a-z0-9]+", text) if len(t) >= 4 and t not in STOPWORDS}


def normalize_question(text: str) -> str:
    """Lowercase, no accents, no punctuation, single spaces (for near-duplicate detection)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def duplicate_summary(df: pd.DataFrame, original_cols: list[str]) -> pd.Series:
    """Counts of duplicated rows at different levels of strictness."""
    as_text = df[original_cols].astype(str)  # lists/arrays are not hashable
    q_norm = df["question"].map(normalize_question)
    return pd.Series({
        "linhas idênticas (todas as colunas)": as_text.duplicated().sum(),
        "linhas idênticas (sem content_base_uuids)": as_text.drop(columns="content_base_uuids").duplicated().sum(),
        "par (id, language) repetido": df.duplicated(["id", "language"]).sum(),
        "question repetida no mesmo idioma (exata)": df.duplicated(["language", "question"], keep=False).sum(),
        "question repetida no mesmo idioma (normalizada)": pd.Series(
            list(zip(df["language"], q_norm))).duplicated(keep=False).sum(),
        "question + content repetidos no mesmo idioma": df.duplicated(["language", "question", "content"], keep=False).sum(),
        "content com mojibake (linhas)": df["content"].str.contains(MOJIBAKE).sum(),
        "content com mojibake (documentos)": df.loc[df["content"].str.contains(MOJIBAKE), "content"].nunique(),
    }, name="nº de linhas")


def chosen_class_name(df: pd.DataFrame) -> pd.Series:
    """Name of the class pointed to by ``chosen_class_id`` inside the row's own ``classes`` (None if absent)."""
    return pd.Series(
        [next((c["class"] for c in classes if c["id"] == chosen), None)
         for classes, chosen in zip(df["classes"], df["chosen_class_id"])],
        index=df.index,
    )


def label_consistency(df: pd.DataFrame) -> pd.Series:
    """Share (%) of rows/ids passing each consistency rule between the label columns."""
    prefix = {"classification": "A", "refusal_input": "N", "refusal_toxic_behavior": "S", "text_generation": "P"}
    qa = {"classification": "negativo", "refusal_input": "negativo",
          "refusal_toxic_behavior": "sensíveis", "text_generation": "positivo"}
    is_clf = df["data_category"] == "classification"
    in_classes = chosen_class_name(df).notna()
    same_per_id = df.groupby("id")[["data_category", "chosen_class_id"]].nunique().eq(1).all(axis=1)
    return pd.Series({
        "prefixo de chosen_class_id bate com data_category": (df["chosen_class_id"].str[0] == df["data_category"].map(prefix)).mean(),
        "data_category_QA bate com data_category": (df["data_category_QA"] == df["data_category"].map(qa)).mean(),
        "classification: chosen_class_id existe em classes": in_classes[is_clf].mean(),
        "outras categorias: chosen_class_id fora de classes": (~in_classes[~is_clf]).mean(),
        "mesmo rótulo do id nos 3 idiomas (por id)": same_per_id.mean(),
    }, name="% ok").mul(100).round(1)


def classification_labels(df: pd.DataFrame) -> pd.DataFrame:
    """One row per classification row: label name, its position and how much of it is in the question.

    label_coverage: share of the label's words that also appear in the question
    (1 = the label repeats the question's words; 0 = no word in common).
    """
    clf = df[df["data_category"] == "classification"]
    label = chosen_class_name(clf)
    position = clf["chosen_class_id"].str[1:].astype(int)
    coverage = [len(tokens(lab) & tokens(q)) / max(len(tokens(lab)), 1)
                for lab, q in zip(label, clf["question"])]
    return pd.DataFrame({
        "id": clf["id"], "language": clf["language"], "question": clf["question"],
        "label": label, "position": position, "n_classes": clf["n_classes"],
        "relative_position": (position - 1) / (clf["n_classes"] - 1),
        "label_coverage": coverage,
    })


def question_in_content(df: pd.DataFrame) -> pd.Series:
    """Share of the question's words that also appear in the row's ``content``."""
    return pd.Series(
        [len(tokens(q) & tokens(c)) / max(len(tokens(q)), 1) for q, c in zip(df["question"], df["content"])],
        index=df.index, name="question_in_content",
    )


def best_class_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Per row: the class (of the row's own ``classes``) whose name shares the most words with the
    question, and that share (same measure as ``label_coverage``: 1 = the class name repeats the
    question's words). For classification rows this is not necessarily the label."""
    rows = []
    for question, classes in zip(df["question"], df["classes"]):
        q = tokens(question)
        cov = [len(q & tokens(c["class"])) / max(len(tokens(c["class"])), 1) for c in classes]
        best = int(np.argmax(cov))
        rows.append((classes[best]["class"], cov[best]))
    return pd.DataFrame(rows, columns=["best_class", "best_class_coverage"], index=df.index)


def classes_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Summary of the ``classes`` list per data_category (expects one row per id, e.g. pt-br only)."""
    lists = df["classes"].map(lambda a: tuple(c["class"] for c in a))
    has_menu = df["classes"].map(lambda a: any(c["class"] in FIXED_MENU for c in a))
    best = best_class_coverage(df)["best_class_coverage"]
    g = df.groupby("data_category")
    return pd.DataFrame({
        "ids": g.size(),
        "listas distintas": lists.groupby(df["data_category"]).nunique(),
        "nº de classes (mediana)": g["n_classes"].median(),
        "com o menu fixo (%)": has_menu.groupby(df["data_category"]).mean().mul(100).round(1),
        "alguma classe com >= 50% do nome na pergunta (%)": best.ge(0.5).groupby(df["data_category"]).mean().mul(100).round(1),
        "alguma classe com 100% do nome na pergunta (nº)": best.ge(1).groupby(df["data_category"]).sum(),
    })


def position_bias(labels: pd.DataFrame, bins: int = 4) -> pd.DataFrame:
    """Observed vs expected share of correct answers in each segment of the class list.

    The list is cut into ``bins`` equal segments by relative position (1st quarter, ...).
    "esperado" assumes the correct class is placed uniformly at random, taking each row's
    own number of classes into account.
    """
    edges = np.linspace(0, 1, bins + 1)
    names = [f"{i + 1}º {'quarto' if bins == 4 else 'segmento'}" for i in range(bins)]

    def segment(rel: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(edges, rel, side="right") - 1, 0, bins - 1)

    observed = np.bincount(segment(labels["relative_position"].to_numpy()), minlength=bins)
    expected = np.zeros(bins)
    for n in labels["n_classes"]:
        expected += np.bincount(segment(np.arange(n) / (n - 1)), minlength=bins) / n
    return pd.DataFrame({"observado (%)": observed / len(labels) * 100,
                         "esperado se aleatório (%)": expected / len(labels) * 100},
                        index=names).round(1)


def lexical_baseline(df: pd.DataFrame) -> pd.Series:
    """Per classification row: does picking the class with the most words in common with the
    question (name + description; ties go to the first one) hit the label?"""
    clf = df[df["data_category"] == "classification"]
    hits = []
    for question, classes, chosen in zip(clf["question"], clf["classes"], clf["chosen_class_id"]):
        q = tokens(question)
        best = max(classes, key=lambda c: len(q & tokens(c["class"] + " " + c["context"])))
        hits.append(best["id"] == chosen)
    return pd.Series(hits, index=clf.index, name="lexical_hit")
