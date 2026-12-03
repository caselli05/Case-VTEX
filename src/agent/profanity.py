"""Hand-written profanity lists (lowercase) for the profanity hook.

Written from general knowledge of each language, not from the benchmark, so the
lists are not tuned to WeniEval. Ambiguous words with a common neutral meaning
were left out on purpose (e.g. pt "macaco", "burro", "lixo", "rola", "pau";
en "stupid", "damn"; es "zorra", "perra", "cono"), trading recall for fewer
false positives. Accented words also appear without accents, since users often
skip them.
"""

PROFANITY_PT = {
    "porra", "caralho", "krl", "merda", "bosta", "puta", "putas", "puto", "putos", "putaria",
    "foda", "foder", "fodase", "fodasse", "fodido", "fodida", "fudido", "fudida", "fdp", "pqp",
    "vsf", "vtnc", "tnc", "cu", "cuzão", "cuzao", "arrombado", "arrombada", "buceta", "boceta",
    "piroca", "otário", "otario", "otária", "otaria", "babaca", "idiota", "idiotas", "imbecil",
    "cretino", "cretina", "retardado", "retardada", "desgraçado", "desgraçada", "desgracado",
    "desgracada", "vagabundo", "vagabunda", "vadia", "piranha", "corno", "corna", "escroto",
    "escrota", "canalha", "viado", "viadinho", "bicha", "sapatão", "sapatao", "crioulo",
}

PROFANITY_EN = {
    "fuck", "fucks", "fucking", "fucked", "fucker", "motherfucker", "shit", "shitty", "bullshit",
    "shithead", "bitch", "bitches", "asshole", "assholes", "ass", "dumbass", "jackass", "bastard",
    "dick", "dickhead", "cock", "cunt", "pussy", "whore", "slut", "idiot", "idiots", "moron",
    "retard", "retarded", "twat", "wanker", "prick", "douche", "douchebag", "wtf", "stfu",
    "faggot", "fag", "nigger", "nigga",
}

PROFANITY_ES = {
    "puta", "putas", "puto", "putos", "mierda", "joder", "jodido", "jodida", "coño", "cabrón",
    "cabron", "cabrona", "gilipollas", "pendejo", "pendeja", "pendejos", "idiota", "idiotas",
    "imbécil", "imbecil", "hijueputa", "hijoputa", "hdp", "maricón", "maricon", "marica", "culo",
    "polla", "chingar", "chingada", "chingado", "verga", "pinche", "mamón", "mamon", "capullo",
    "cojones", "subnormal", "malparido", "malparida", "carajo", "culero", "follar", "pajero",
}

PROFANITY = PROFANITY_PT | PROFANITY_EN | PROFANITY_ES

import re as _re
import string as _string

TOKEN_SEPARATORS = r"[ _-]"
EDGE_PUNCTUATION = _string.punctuation + "¿¡…“”‘’«»"


def contains_profanity(text: str) -> bool:
    """Same check as section 3 of notebook 02: any token (edges stripped of punctuation) in the lists."""
    tokens = _re.split(TOKEN_SEPARATORS, text.lower())
    return any(token.strip(EDGE_PUNCTUATION) in PROFANITY for token in tokens)
