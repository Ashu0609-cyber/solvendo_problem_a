#!/usr/bin/env python3
"""Standalone company-matching pipeline for Problem A (Frozen Variant B).

Usage:
    python3 match_companies.py <register_a.csv> <register_b.csv> <output_matches.csv>

Pure Python 3.11 standard library only. Does not read sample_key.csv, holdout
labels, or any external data at runtime.

Strategy (Frozen Variant B):
  1. Normalization (L1-L7 company names with separate legal_suffix, city/address
     swap repair, jurisdiction-aware 3-letter city codes preserving KOL ambiguity,
     candidate-set incorporation dates treating placeholders/invalid as missing).
  2. Candidate Generation (Core Union S1-S5a with merged provenance, preserving
     one-to-many matches and blank-name pairs).
  3. 21-Feature Extraction + Frozen 70%-Dev L2 Logistic Regression (l2_lambda=1.0).
  4. Deterministic Hard-Conflict Vetoes (date/addr/ref/city conflict -> 0.0).
  5. Probability Threshold (0.35) + A-Side Group Competition
     (suppress only if max_p_A >= 0.90 and max_p_A - p >= 0.25).
"""
from __future__ import annotations

import collections
import csv
import datetime
import math
import re
import sys
from typing import Any

# ===========================================================================
# 1. FROZEN NORMALIZATION CONSTANTS & FUNCTIONS (from scratch/normalize.py)
# ===========================================================================
LEGAL_CANON: dict[str, str] = {
    "limited": "ltd",
    "corporation": "corp",
    "incorporated": "inc",
    "aktiengesellschaft": "ag",
    "private": "pvt",
}

ABBREV_MAP: dict[str, str] = {
    "intl": "international",
    "os": "overseas",
    "bros": "brothers",
    "pharma": "pharmaceuticals",
    "elec": "electronics",
    "chem": "chemicals",
    "infra": "infrastructure",
    "ent": "enterprises",
    "tech": "technologies",
    "engg": "engineering",
    "inds": "industries",
}

LEGAL_TOKENS: frozenset[str] = frozenset({
    "ltd", "pvt", "pte", "corp", "inc", "llc", "plc",
    "gmbh", "ag", "sa", "sarl", "ltda", "nv", "bv", "kk", "fze",
})

_RE_WS = re.compile(r"\s+")
_RE_JOIN_PUNCT = re.compile(r"[.,'/]")
_RE_OTHER_PUNCT = re.compile(r"[^a-z0-9&]+")
_RE_KK = re.compile(r"\bkabushik[i]? kaisha\b")
_RE_GLUED_LIMITED = re.compile(r"limited$")
_RE_DUP = re.compile(r"(.)\1+")

CITY_TO_JURISDICTION: dict[str, str] = {
    "abu dhabi": "AE", "dubai": "AE", "sharjah": "AE",
    "belo horizonte": "BR", "curitiba": "BR", "rio de janeiro": "BR", "sao paulo": "BR",
    "berlin": "DE", "dusseldorf": "DE", "frankfurt": "DE", "hamburg": "DE",
    "koln": "DE", "munchen": "DE", "stuttgart": "DE",
    "lille": "FR", "lyon": "FR", "marseille": "FR", "nantes": "FR",
    "paris": "FR", "toulouse": "FR",
    "birmingham": "GB", "bristol": "GB", "edinburgh": "GB", "glasgow": "GB",
    "leeds": "GB", "london": "GB", "manchester": "GB", "sheffield": "GB",
    "ahmedabad": "IN", "bengaluru": "IN", "chennai": "IN", "delhi": "IN",
    "hyderabad": "IN", "indore": "IN", "jaipur": "IN", "kolkata": "IN",
    "mumbai": "IN", "pune": "IN", "surat": "IN",
    "fukuoka": "JP", "nagoya": "JP", "osaka": "JP", "tokyo": "JP", "yokohama": "JP",
    "amsterdam": "NL", "eindhoven": "NL", "rotterdam": "NL", "utrecht": "NL",
    "singapore": "SG",
    "atlanta": "US", "boston": "US", "chicago": "US", "dallas": "US",
    "denver": "US", "houston": "US", "new york": "US", "phoenix": "US", "seattle": "US",
}


def _build_code_map() -> dict[str, frozenset[str]]:
    tmp: dict[str, set[str]] = {}
    for city in CITY_TO_JURISDICTION:
        code = re.sub(r"[^a-z]", "", city)[:3].upper()
        tmp.setdefault(code, set()).add(city)
    return {k: frozenset(v) for k, v in tmp.items()}


CITY_CODE_MAP: dict[str, frozenset[str]] = _build_code_map()
KNOWN_CITIES: frozenset[str] = frozenset(CITY_TO_JURISDICTION.keys())

_RE_ADDR = re.compile(r"^(\d+)\s+([A-Za-z ]+?),\s*([A-Za-z ]+)$")
_RE_CITY_CODE = re.compile(r"^[A-Z]{3}$")

_PLACEHOLDER_DATES: frozenset[str] = frozenset({"", "N/A", "NA", "-", "NULL", "NONE", "0000-00-00"})
_MONTHS: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_RE_ISO_DATE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_RE_DMONY_DATE = re.compile(r"^(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{4})$")
_RE_YEAR_ONLY = re.compile(r"^(\d{4})$")
_RE_SLASH_DATE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_RE_REG_REF = re.compile(r"^[A-Za-z](\d{8})$")


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def normalize_name(raw_name: Any) -> dict[str, str | None]:
    s = _clean_str(raw_name)
    if s is None:
        return {"name_norm": None, "name_key": None, "name_core": None, "legal_suffix": None}
    s = _RE_WS.sub(" ", s.lower()).strip()
    s = _RE_JOIN_PUNCT.sub("", s)
    s = _RE_WS.sub(" ", _RE_OTHER_PUNCT.sub(" ", s)).strip()
    if not s:
        return {"name_norm": None, "name_key": None, "name_core": None, "legal_suffix": None}
    tokens = ["and" if t == "&" else t for t in s.split()]
    tokens = [LEGAL_CANON.get(t, t) for t in tokens]
    tokens = [
        "pvt" if t == "p" and i + 1 < len(tokens) and tokens[i + 1] == "ltd" else t
        for i, t in enumerate(tokens)
    ]
    tokens = [ABBREV_MAP.get(t, t) for t in tokens]
    name_norm = _RE_KK.sub("kk", " ".join(tokens))
    norm_tokens = name_norm.split()
    idx = len(norm_tokens)
    while idx > 0 and (
        norm_tokens[idx - 1] in LEGAL_TOKENS
        or (norm_tokens[idx - 1] == "co" and idx < len(norm_tokens) and norm_tokens[idx] == "ltd")
    ):
        idx -= 1
    core_tokens = norm_tokens[:idx]
    suffix_tokens = norm_tokens[idx:]
    name_core = " ".join(core_tokens) if core_tokens else None
    legal_suffix = " ".join(suffix_tokens) if suffix_tokens else None
    name_key = _RE_GLUED_LIMITED.sub("ltd", name_norm.replace(" ", ""))
    return {
        "name_norm": name_norm,
        "name_key": name_key or None,
        "name_core": name_core,
        "legal_suffix": legal_suffix,
    }


def _is_bare_city_or_code(val: str | None) -> bool:
    if val is None:
        return False
    return bool(_RE_CITY_CODE.match(val)) or (val.lower() in KNOWN_CITIES)


def repair_city_address(raw_city: Any, raw_address: Any) -> tuple[str | None, str | None, bool]:
    c = _clean_str(raw_city)
    a = _clean_str(raw_address)
    c_is_addr = bool(c and _RE_ADDR.match(c))
    a_is_addr = bool(a and _RE_ADDR.match(a))
    if c_is_addr and not a_is_addr:
        if _is_bare_city_or_code(a):
            return a, c, True
        return None, c, True
    if not a_is_addr and _is_bare_city_or_code(a):
        if c is None:
            return a, None, True
        return c, None, True
    return c, a, False


def normalize_city_address_jurisdiction(
    raw_city: Any, raw_address: Any, raw_jurisdiction: Any
) -> dict[str, Any]:
    jur_raw = _clean_str(raw_jurisdiction)
    jur_norm = jur_raw.upper() if jur_raw is not None else None
    city_rep, addr_rep, swapped = repair_city_address(raw_city, raw_address)
    addr_match = _RE_ADDR.match(addr_rep) if addr_rep else None
    if addr_match:
        num = int(addr_match.group(1))
        tmpl = _RE_WS.sub(" ", addr_match.group(2).strip().lower())
        addr_city = _RE_WS.sub(" ", addr_match.group(3).strip().lower())
        addr_norm: str | None = f"{num} {tmpl}, {addr_city}"
    elif addr_rep is not None:
        addr_city = None
        addr_norm = _RE_WS.sub(" ", addr_rep.strip().lower())
    else:
        addr_city = None
        addr_norm = None

    city_from_address = False
    city_token = city_rep
    if city_token is None and addr_city is not None:
        city_token = addr_city
        city_from_address = True

    city_candidates: frozenset[str] | None = None
    if city_token is not None:
        if _RE_CITY_CODE.match(city_token):
            cands = CITY_CODE_MAP.get(city_token)
            if cands is None:
                city_candidates = frozenset({city_token.lower()})
            else:
                filtered = set(cands)
                if jur_norm is not None:
                    by_jur = {c for c in filtered if CITY_TO_JURISDICTION.get(c) == jur_norm}
                    if by_jur:
                        filtered = by_jur
                if len(filtered) > 1 and addr_city is not None and addr_city in filtered:
                    filtered = {addr_city}
                city_candidates = frozenset(filtered)
        else:
            city_candidates = frozenset({_RE_WS.sub(" ", city_token.strip().lower())})

    city_is_ambiguous = bool(city_candidates is not None and len(city_candidates) > 1)
    city_norm: str | None = (
        next(iter(city_candidates))
        if city_candidates is not None and len(city_candidates) == 1
        else None
    )
    jur_inferred: str | None = None
    if jur_norm is None and city_norm is not None:
        jur_inferred = CITY_TO_JURISDICTION.get(city_norm)

    return {
        "city_address_swapped": swapped,
        "address_repaired": addr_rep,
        "address_norm": addr_norm,
        "city_repaired": city_rep,
        "city_from_address": city_from_address,
        "city_candidates": city_candidates,
        "city_norm": city_norm,
        "city_is_ambiguous": city_is_ambiguous,
        "jurisdiction_norm": jur_norm,
        "jurisdiction_inferred": jur_inferred,
        "jurisdiction_effective": jur_norm if jur_norm is not None else jur_inferred,
    }


def _valid_ymd(year: int, month: int, day: int) -> bool:
    try:
        datetime.date(year, month, day)
        return True
    except ValueError:
        return False


def normalize_date(raw_date: Any) -> dict[str, Any]:
    s = _clean_str(raw_date)
    if s is None:
        return {"inc_date_status": "missing", "inc_date_candidates": frozenset(), "inc_year": None}
    if s.upper() in _PLACEHOLDER_DATES:
        return {"inc_date_status": "placeholder", "inc_date_candidates": frozenset(), "inc_year": None}
    if m := _RE_ISO_DATE.match(s):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_ymd(y, mo, d):
            return {"inc_date_status": "exact", "inc_date_candidates": frozenset({(y, mo, d)}), "inc_year": y}
        return {"inc_date_status": "invalid", "inc_date_candidates": frozenset(), "inc_year": None}
    if m := _RE_DMONY_DATE.match(s):
        d = int(m.group(1))
        mo = _MONTHS.get(m.group(2)[:3].lower())
        y = int(m.group(3))
        if mo is not None and _valid_ymd(y, mo, d):
            return {"inc_date_status": "exact", "inc_date_candidates": frozenset({(y, mo, d)}), "inc_year": y}
        return {"inc_date_status": "invalid", "inc_date_candidates": frozenset(), "inc_year": None}
    if m := _RE_YEAR_ONLY.match(s):
        y = int(m.group(1))
        if 1800 <= y <= 2100:
            return {"inc_date_status": "year_only", "inc_date_candidates": frozenset({(y, None, None)}), "inc_year": y}
        return {"inc_date_status": "invalid", "inc_date_candidates": frozenset(), "inc_year": None}
    if m := _RE_SLASH_DATE.match(s):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        cands: set[tuple[int, int | None, int | None]] = set()
        if _valid_ymd(y, b, a):
            cands.add((y, b, a))
        if _valid_ymd(y, a, b):
            cands.add((y, a, b))
        if not cands:
            return {"inc_date_status": "invalid", "inc_date_candidates": frozenset(), "inc_year": None}
        status = "ambiguous" if len(cands) == 2 else "exact"
        return {"inc_date_status": status, "inc_date_candidates": frozenset(cands), "inc_year": y}
    return {"inc_date_status": "unrecognized", "inc_date_candidates": frozenset(), "inc_year": None}


def compare_date_candidates(
    cand_a: frozenset[tuple[int, int | None, int | None]],
    cand_b: frozenset[tuple[int, int | None, int | None]],
) -> str:
    if not cand_a or not cand_b:
        return "missing"
    if not ({c[0] for c in cand_a} & {c[0] for c in cand_b}):
        return "conflict"
    full_a = {c for c in cand_a if c[1] is not None}
    full_b = {c for c in cand_b if c[1] is not None}
    if not full_a or not full_b:
        return "year_only_agree"
    if not (full_a & full_b):
        return "conflict"
    if len(full_a) == 1 and len(full_b) == 1:
        return "exact_agree"
    return "ambiguous_agree"


def normalize_registry_ref(raw_ref: Any) -> str | None:
    s = _clean_str(raw_ref)
    if s is None:
        return None
    m = _RE_REG_REF.match(s)
    return m.group(1) if m else s


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    out["record_id"] = str(record.get("record_id", "")).strip()
    out.update(normalize_name(record.get("name")))
    out.update(
        normalize_city_address_jurisdiction(
            record.get("city"), record.get("address_line"), record.get("jurisdiction")
        )
    )
    out.update(normalize_date(record.get("incorporated")))
    out["registry_ref_num"] = normalize_registry_ref(record.get("registry_ref"))
    return out


# ===========================================================================
# 2. FROZEN CANDIDATE GENERATION (Core Union S1-S5a, from scratch/candidates.py)
# ===========================================================================
NAME_STAGES = frozenset({
    "S2_exact_name_jur", "S3a_typo_dedup_anagram", "S3b_typo_sym_del1",
    "S3c_truncated_prefix", "S3d_token_stem_industry",
})
CONTEXT_STAGES = frozenset({"S1_registry_ref", "S4_exact_address", "S5a_full_date"})


def jur_compatible(ra: dict[str, Any], rb: dict[str, Any]) -> bool:
    ja, jb = ra["jurisdiction_effective"], rb["jurisdiction_effective"]
    return not (ja and jb and ja != jb)


def city_compatible(ra: dict[str, Any], rb: dict[str, Any]) -> bool:
    ca, cb = ra["city_candidates"], rb["city_candidates"]
    return not (ca and cb and not (ca & cb))


def date_compatible(ra: dict[str, Any], rb: dict[str, Any]) -> bool:
    return compare_date_candidates(ra["inc_date_candidates"], rb["inc_date_candidates"]) != "conflict"


def _full_dates(r: dict[str, Any]) -> list[tuple[int, int, int]]:
    return [c for c in r["inc_date_candidates"] if c[1] is not None]


def _add_pair(prov: dict[tuple[str, str], set[str]], a_id: str, b_id: str, stage: str) -> None:
    key = (a_id, b_id)
    s = prov.get(key)
    if s is None:
        prov[key] = {stage}
    else:
        s.add(stage)


def generate_candidates(
    records_a: list[dict[str, Any]], records_b: list[dict[str, Any]]
) -> dict[tuple[str, str], frozenset[str]]:
    prov: dict[tuple[str, str], set[str]] = {}

    # S1: Registry reference
    idx_ref: dict[str, list[str]] = collections.defaultdict(list)
    for rb in records_b:
        if rb["registry_ref_num"]:
            idx_ref[rb["registry_ref_num"]].append(rb["record_id"])
    for ra in records_a:
        ref = ra["registry_ref_num"]
        if ref:
            aid = ra["record_id"]
            for bid in idx_ref.get(ref, ()):
                _add_pair(prov, aid, bid, "S1_registry_ref")
    del idx_ref

    # S2: Exact name_key + jur_compatible
    idx_nk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rb in records_b:
        if rb["name_key"]:
            idx_nk[rb["name_key"]].append(rb)
    for ra in records_a:
        k = ra["name_key"]
        if k:
            aid = ra["record_id"]
            for rb in idx_nk.get(k, ()):
                if jur_compatible(ra, rb):
                    _add_pair(prov, aid, rb["record_id"], "S2_exact_name_jur")
    del idx_nk

    # S3a: Typo dedup + anagram (pos 0 fixed) + jur + city
    idx_dedup: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    idx_ana: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rb in records_b:
        k = rb["name_key"]
        if k and len(k) >= 3:
            idx_dedup[_RE_DUP.sub(r"\1", k)].append(rb)
            idx_ana[(k[0], "".join(sorted(k)))].append(rb)
    for ra in records_a:
        k = ra["name_key"]
        if not k or len(k) < 3:
            continue
        aid = ra["record_id"]
        emitted: set[str] = set()
        for rb in idx_dedup.get(_RE_DUP.sub(r"\1", k), ()):
            bid = rb["record_id"]
            if bid not in emitted and jur_compatible(ra, rb) and city_compatible(ra, rb):
                emitted.add(bid)
                _add_pair(prov, aid, bid, "S3a_typo_dedup_anagram")
        for rb in idx_ana.get((k[0], "".join(sorted(k))), ()):
            bid = rb["record_id"]
            if bid not in emitted and jur_compatible(ra, rb) and city_compatible(ra, rb):
                emitted.add(bid)
                _add_pair(prov, aid, bid, "S3a_typo_dedup_anagram")
    del idx_dedup, idx_ana

    # S3b: Symmetric delete-1 excluding pos 0 + jur + city
    idx_del: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rb in records_b:
        k = rb["name_key"]
        if not k or len(k) < 4:
            continue
        idx_del[k].append(rb)
        for i in range(1, len(k)):
            idx_del[k[:i] + k[i + 1:]].append(rb)
    for ra in records_a:
        k = ra["name_key"]
        if not k or len(k) < 4:
            continue
        aid = ra["record_id"]
        emitted = set()
        for rb in idx_del.get(k, ()):
            bid = rb["record_id"]
            if bid not in emitted and jur_compatible(ra, rb) and city_compatible(ra, rb):
                emitted.add(bid)
                _add_pair(prov, aid, bid, "S3b_typo_sym_del1")
        for i in range(1, len(k)):
            for rb in idx_del.get(k[:i] + k[i + 1:], ()):
                bid = rb["record_id"]
                if bid not in emitted and jur_compatible(ra, rb) and city_compatible(ra, rb):
                    emitted.add(bid)
                    _add_pair(prov, aid, bid, "S3b_typo_sym_del1")
    del idx_del

    # S3c: Truncated prefix (min_len=8) + jur + city
    idx_pfx: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rb in records_b:
        k = rb["name_key"]
        if k and len(k) >= 8:
            idx_pfx[k[:8]].append(rb)
    for ra in records_a:
        ka = ra["name_key"]
        if not ka or len(ka) < 8:
            continue
        aid = ra["record_id"]
        for rb in idx_pfx.get(ka[:8], ()):
            kb = rb["name_key"]
            if ka == kb or ka.startswith(kb) or kb.startswith(ka):
                if jur_compatible(ra, rb) and city_compatible(ra, rb):
                    _add_pair(prov, aid, rb["record_id"], "S3c_truncated_prefix")
    del idx_pfx

    # S3d: Token (stem, industry) + jur + city
    idx_tok: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rb in records_b:
        c = rb["name_core"]
        if c:
            w = c.split()
            idx_tok[(w[0], w[-1]) if len(w) >= 2 else (w[0], "")].append(rb)
    for ra in records_a:
        c = ra["name_core"]
        if c:
            w = c.split()
            key = (w[0], w[-1]) if len(w) >= 2 else (w[0], "")
            aid = ra["record_id"]
            for rb in idx_tok.get(key, ()):
                if jur_compatible(ra, rb) and city_compatible(ra, rb):
                    _add_pair(prov, aid, rb["record_id"], "S3d_token_stem_industry")
    del idx_tok

    # S4: Exact address_norm + date_compatible
    idx_addr: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rb in records_b:
        if rb["address_norm"]:
            idx_addr[rb["address_norm"]].append(rb)
    for ra in records_a:
        addr = ra["address_norm"]
        if addr:
            aid = ra["record_id"]
            for rb in idx_addr.get(addr, ()):
                if date_compatible(ra, rb):
                    _add_pair(prov, aid, rb["record_id"], "S4_exact_address")
    del idx_addr

    # S5a: Full incorporation date + jur + city
    idx_dt: dict[tuple[int, int, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for rb in records_b:
        for d in _full_dates(rb):
            idx_dt[d].append(rb)
    for ra in records_a:
        ds = _full_dates(ra)
        if not ds:
            continue
        aid = ra["record_id"]
        emitted = set()
        for d in ds:
            for rb in idx_dt.get(d, ()):
                bid = rb["record_id"]
                if bid not in emitted and jur_compatible(ra, rb) and city_compatible(ra, rb):
                    emitted.add(bid)
                    _add_pair(prov, aid, bid, "S5a_full_date")
    del idx_dt

    return {pair: frozenset(st) for pair, st in prov.items()}


# ===========================================================================
# 3. FROZEN 21-FEATURE EXTRACTOR & 70%-DEV L2 LOGISTIC REGRESSION (VARIANT B)
# ===========================================================================
# Trained offline strictly on the 70% dev candidate set (n=1,532, SEED=20261206,
# l2_lambda=1.0, max_iter=30, tol=1e-8). Never refit on holdout or test data.
MODEL_MEANS: tuple[float, ...] = (
    0.6566579634464752,
    0.8867299397730863,
    0.7716508143727475,
    0.6690600522193212,
    0.05613577023498695,
    0.0039164490861618795,
    0.8302872062663186,
    0.14425587467362924,
    0.9060052219321149,
    0.6677545691906005,
    0.0026109660574412533,
    0.2010443864229765,
    0.020887728459530026,
    0.2402088772845953,
    0.09595300261096605,
    0.06788511749347259,
    0.5959530026109661,
    0.06592689295039164,
    0.02154046997389034,
    0.32114882506527415,
    0.0639686684073107,
)

MODEL_STDS: tuple[float, ...] = (
    0.4748244754525677,
    0.18501586212215554,
    0.3445585412393325,
    0.47055148362702726,
    0.23018372126436873,
    0.062458870568697145,
    0.3753802890094107,
    0.3513489964348486,
    0.29182145185687214,
    0.47101847576892036,
    0.051030862364730735,
    0.40078116361773186,
    0.143008500654091,
    0.42721022056859453,
    0.2945267795989094,
    0.2515486599375377,
    0.49070665502919886,
    0.2481542619748843,
    0.14517740226080134,
    0.4669178270578953,
    0.24469711455083554,
)

# Index 0 is bias; indices 1..21 correspond to the 21 standardized features
MODEL_WEIGHTS: tuple[float, ...] = (
    3.8808303734617393,
    0.9410023178245716,
    0.8141621806494526,
    0.4834968856432967,
    1.9393321003363035,
    1.2649119070871866,
    0.30794125540336753,
    0.1382827306920017,
    -0.7809360037355285,
    0.1890119238555131,
    0.6273722590979224,
    -0.4442999277018173,
    0.34040603940818226,
    -0.8913978064157523,
    1.1037518511393853,
    1.0505601984550772,
    -1.746975840814782,
    -0.6959407389400195,
    0.6983691685639428,
    -0.3856080854449831,
    0.5178138735557075,
    0.650446254214211,
)

FINAL_THRESHOLD = 0.35
COMP_TOP_MIN = 0.90
COMP_MARGIN = 0.25


def _osa_distance(a: str, b: str, cap: int = 10) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    prev2: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)  # type: ignore[index]
            cur[j] = v
        prev2, prev = prev, cur
        if min(prev) > cap:
            return cap + 1
    return prev[lb]


def _is_clean_1edit_typo(a: str, b: str) -> int:
    if not a or not b or a == b or a[0] != b[0]:
        return 0
    la, lb = len(a), len(b)
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]:
            return 1
        return 0
    if abs(la - lb) == 1:
        short, long_ = (a, b) if la < lb else (b, a)
        for i in range(1, len(long_)):
            if long_[:i] + long_[i + 1:] == short:
                return 1
    return 0


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 500.0)))
    ez = math.exp(max(z, -500.0))
    return ez / (1.0 + ez)


def score_pair(ra: dict[str, Any], rb: dict[str, Any], stages: frozenset[str]) -> float:
    """Compute Variant A/B hybrid probability (0.0 if any hard conflict veto triggers)."""
    # Hard conflict vetoes first (fast path)
    dc = compare_date_candidates(ra["inc_date_candidates"], rb["inc_date_candidates"])
    if dc == "conflict":
        return 0.0
    aa, ab = ra["address_norm"], rb["address_norm"]
    if aa and ab and aa != ab:
        return 0.0
    rfa, rfb = ra["registry_ref_num"], rb["registry_ref_num"]
    if rfa and rfb and rfa != rfb:
        return 0.0
    cca, ccb = ra["city_candidates"], rb["city_candidates"]
    if cca and ccb and not (cca & ccb):
        return 0.0

    # 21-feature vector in exact MODEL_WEIGHTS order
    ka, kb = ra["name_key"], rb["name_key"]
    ca, cb = ra["name_core"], rb["name_core"]
    both_name = bool(ka and kb)
    name_key_exact = float(both_name and ka == kb)
    if both_name:
        osa = _osa_distance(ka, kb, cap=10)
        name_key_edit_sim = max(0.0, 1.0 - osa / max(len(ka), len(kb)))
        ta = set(ca.split()) if ca else set()
        tb = set(cb.split()) if cb else set()
        name_token_jaccard = len(ta & tb) / len(ta | tb) if (ta or tb) else 0.0
        name_prefix_match = float(min(len(ka), len(kb)) >= 8 and (ka.startswith(kb) or kb.startswith(ka)))
        name_typo_clean_1edit = float(_is_clean_1edit_typo(ka, kb))
    else:
        name_key_edit_sim = 0.0
        name_token_jaccard = 0.0
        name_prefix_match = 0.0
        name_typo_clean_1edit = 0.0

    name_either_blank = float(not both_name)
    sa, sb = ra["legal_suffix"], rb["legal_suffix"]
    legal_suffix_agree = float(bool(sa and sb and sa == sb))
    legal_suffix_conflict = float(bool(sa and sb and sa != sb))

    jea, jeb = ra["jurisdiction_effective"], rb["jurisdiction_effective"]
    jur_eff_agree = float(bool(jea and jeb and jea == jeb))
    cna, cnb = ra["city_norm"], rb["city_norm"]
    city_exact_agree = float(bool(cna and cnb and cna == cnb))
    city_conflict = 0.0  # already vetoed above

    addr_exact = float(bool(aa and ab and aa == ab))
    addr_conflict = 0.0  # already vetoed above

    date_full_agree = float(dc in ("exact_agree", "ambiguous_agree"))
    date_year_only_agree = float(dc == "year_only_agree")
    date_conflict = 0.0  # already vetoed above
    date_either_missing = float(dc == "missing")

    ref_agree = float(bool(rfa and rfb and rfa == rfb))
    ref_conflict = 0.0  # already vetoed above

    blk_name_and_context = float(bool(stages & NAME_STAGES) and bool(stages & CONTEXT_STAGES))
    blk_multi_context = float(len(stages & CONTEXT_STAGES) >= 2)

    vec = (
        name_key_exact, name_key_edit_sim, name_token_jaccard, name_prefix_match,
        name_typo_clean_1edit, name_either_blank, legal_suffix_agree, legal_suffix_conflict,
        jur_eff_agree, city_exact_agree, city_conflict, addr_exact, addr_conflict,
        date_full_agree, date_year_only_agree, date_conflict, date_either_missing,
        ref_agree, ref_conflict, blk_name_and_context, blk_multi_context,
    )

    z = MODEL_WEIGHTS[0]
    for j in range(21):
        z += MODEL_WEIGHTS[j + 1] * ((vec[j] - MODEL_MEANS[j]) / MODEL_STDS[j])
    return _sigmoid(z)


# ===========================================================================
# 4. IO & END-TO-END RUNNER
# ===========================================================================
def load_register(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or not str(row.get("record_id", "")).strip():
                continue
            records.append(normalize_record(row))
    return records


def run_pipeline(path_a: str, path_b: str, output_path: str) -> list[tuple[str, str]]:
    records_a = load_register(path_a)
    records_b = load_register(path_b)
    ad = {r["record_id"]: r for r in records_a}
    bd = {r["record_id"]: r for r in records_b}

    candidates = generate_candidates(records_a, records_b)

    # Score all candidates with Hybrid (LR + hard vetoes)
    scored: list[tuple[str, str, float]] = []
    max_p_by_a: dict[str, float] = collections.defaultdict(float)
    for (aid, bid), stages in sorted(candidates.items()):
        p = score_pair(ad[aid], bd[bid], stages)
        scored.append((aid, bid, p))
        if p > max_p_by_a[aid]:
            max_p_by_a[aid] = p

    # Threshold + Variant B A-side group competition (preserves 1-to-many)
    matches: list[tuple[str, str]] = []
    for aid, bid, p in scored:
        if p < FINAL_THRESHOLD:
            continue
        mp = max_p_by_a[aid]
        if mp >= COMP_TOP_MIN and (mp - p) >= COMP_MARGIN:
            continue
        matches.append((aid, bid))

    # Write headerless 2-column CSV (UTF-8, LF line endings)
    with open(output_path, mode="w", newline="\n", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        for aid, bid in matches:
            writer.writerow((aid, bid))

    return matches


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        sys.stderr.write(
            f"Usage: {argv[0]} <register_a.csv> <register_b.csv> <output_matches.csv>\n"
        )
        return 2
    run_pipeline(argv[1], argv[2], argv[3])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
