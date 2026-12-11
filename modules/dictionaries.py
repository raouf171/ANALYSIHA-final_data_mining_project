import json
import os
import re
import unicodedata
from functools import lru_cache
from typing import Dict, Optional, Pattern, Tuple

DICTIONNAIRE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "dictionnaire"
)


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_key(text: str) -> str:
    """Normalize a column name or dictionary key into snake_case ASCII."""
    s = str(text).strip()
    # Split camelCase / PascalCase boundaries
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = strip_accents(s).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def normalize_column_name(raw_name: str) -> Tuple[str, Optional[str]]:
    """
    Extract any unit hint inside parentheses or brackets, then normalize the name.
    Example: 'Prix Unitaire (DA)' -> ('prix_unitaire', 'DA')
    """
    s = str(raw_name).strip()
    header_unit: Optional[str] = None
    match = re.search(r"[\(\[]\s*([^\)\]]+?)\s*[\)\]]", s)
    if match:
        candidate = match.group(1).strip()
        if candidate:
            header_unit = candidate
        s = (s[: match.start()] + " " + s[match.end() :]).strip()
    return normalize_key(s), header_unit


def _load_json(filename: str) -> dict:
    path = os.path.join(DICTIONNAIRE_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_righttype() -> Dict[str, str]:
    raw = _load_json("righttype.json")
    return {normalize_key(k): str(v).strip().lower() for k, v in raw.items()}


@lru_cache(maxsize=1)
def load_column_units() -> Dict[str, str]:
    raw = _load_json("column_units.json")
    return {normalize_key(k): str(v).strip().lower() for k, v in raw.items()}


@lru_cache(maxsize=1)
def load_unit_dictionary() -> Dict[str, Dict[str, str]]:
    """Return { category: { alias_upper_or_raw: canonical_unit } }."""
    raw = _load_json("unit_dictionary.json")
    result: Dict[str, Dict[str, str]] = {}
    for category, mapping in raw.items():
        cat = str(category).strip().lower()
        cat_map: Dict[str, str] = {}
        for alias, canonical in mapping.items():
            alias_clean = str(alias).strip()
            if not alias_clean:
                continue
            cat_map[alias_clean.upper()] = str(canonical).strip()
            no_acc = strip_accents(alias_clean).upper()
            if no_acc not in cat_map:
                cat_map[no_acc] = str(canonical).strip()
        result[cat] = cat_map
    return result


# Number token supporting optional sign, spaces/NBSP/apostrophe thousands, comma/dot decimal
_NUMBER_RE = r"[+-]?(?:\d[\d\s\u00A0\u202F'’.,]*\d|\d)"


@lru_cache(maxsize=1)
def compile_unit_patterns() -> Dict[str, Pattern[str]]:
    """
    Build one compiled full-string regex per unit category.
    Matches ONLY when the entire string is: [prefix_unit] <number> [suffix_unit]
    with at least one unit present. Aliases sorted longest-first.
    """
    unit_dict = load_unit_dictionary()
    patterns: Dict[str, Pattern[str]] = {}

    for category, alias_map in unit_dict.items():
        aliases = sorted(alias_map.keys(), key=len, reverse=True)
        escaped = [re.escape(a) for a in aliases if a]
        if not escaped:
            continue
        unit_alt = "|".join(escaped)
        pattern_str = (
            rf"^\s*(?:"
            rf"(?P<pre>{unit_alt})\s*(?P<num1>{_NUMBER_RE})"
            rf"|(?P<num2>{_NUMBER_RE})\s*(?P<post>{unit_alt})"
            rf")\s*$"
        )
        patterns[category] = re.compile(pattern_str, re.IGNORECASE)

    return patterns


def resolve_canonical_unit(category: str, matched_alias: str) -> str:
    unit_dict = load_unit_dictionary()
    cat_map = unit_dict.get(category, {})
    key = matched_alias.strip().upper()
    if key in cat_map:
        return cat_map[key]
    key_no_acc = strip_accents(key)
    return cat_map.get(key_no_acc, matched_alias.strip())


def lookup_dictionary(
    normalized_name: str, dictionary: Dict[str, str]
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Match normalized_name against dictionary.
    Returns (value, source, matched_key) where source is 'exact' | 'token' | None.
    """
    if not normalized_name:
        return None, None, None

    if normalized_name in dictionary:
        return dictionary[normalized_name], "exact", normalized_name

    tokens = [t for t in normalized_name.split("_") if t]
    n = len(tokens)
    for length in range(n - 1, 0, -1):
        for start in range(0, n - length + 1):
            candidate = "_".join(tokens[start : start + length])
            if candidate in dictionary:
                return dictionary[candidate], "token", candidate

    return None, None, None
