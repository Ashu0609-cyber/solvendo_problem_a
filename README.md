# Solvendo Problem A — Company Entity Reconciliation

## Approach

This submission implements a deterministic, pure-Python 3.11 entity reconciliation pipeline (**Frozen Variant B**) that preserves one-to-many matches (never forcing one-to-one assignment) and does not access `sample_key.csv` at runtime:

1. **Normalization:** Safe cumulative `L1–L7` company-name cleanup (case, whitespace, punctuation, `&`→`and`, legal suffix standardization, 11 verified abbreviations, spaceless `name_key`, separate `legal_suffix`/`name_core`), city/address column-swap repair, jurisdiction-aware 3-letter city-code expansion preserving ambiguous `KOL`, and candidate-set incorporation-date parsing (preserving ambiguous slash dates and treating placeholders/invalid dates as missing).
2. **Candidate Generation (Core Union `S1–S5a`):** Union of registry reference, exact `name_key` (jurisdiction-compatible), typo `dedup+anagram`, symmetric delete-1 (excluding position 0), truncated prefix (`len >= 8`), token `(stem, industry)`, exact normalized address (date-compatible), and full incorporation date (jurisdiction/city-compatible) with merged stage provenance.
3. **Scoring & Post-Processing:** 21-feature L2-regularized Logistic Regression (`l2_lambda = 1.0`, trained offline exclusively on the 70% dev split) combined with four deterministic hard-conflict vetoes (`date_conflict`, `addr_conflict`, `ref_conflict`, `city_conflict`), probability threshold `0.35`, and A-side group competition (suppressing a candidate only if another candidate for the same `a_record_id` has probability `>= 0.90` and exceeds it by `>= 0.25`).

## Requirements & Execution

- **Requirements:** Python 3.11+ (standard library only — no `pandas`, `numpy`, `scikit-learn`, or network access).
- **Run command:**

```bash
./run.sh register_a.csv register_b.csv matches.csv
```

On systems without a POSIX shell, you can invoke the Python entry point directly:

```bash
python3 match_companies.py register_a.csv register_b.csv matches.csv
```

Output is written as a headerless, UTF-8, 2-column CSV (`a_record_id,b_record_id`) with no duplicate pairs (`31,144` pairs on the supplied registers; ~17s runtime on a single core).

## `claims.json` & Measured Holdout Metrics

`claims.json` reports our end-to-end metrics measured once on an untouched 30% holdout of `sample_key.csv` (70/30 split grouped strictly by `a_record_id`, `SEED = 20261206`; 750 holdout A records, 486 true pairs, 280 no-match A records):

- **Expected Precision:** `0.9870` (`456 / 462`)
- **Expected Recall (End-to-End):** `0.9383` (`456 / 486`, including `24` pairs missed during blocking and `6` rejected by the classifier)
- **Expected F1 (End-to-End):** `0.9620`

> **Note:** These figures are empirical estimates from the untouched 30% holdout of `sample_key.csv` and are **not** guaranteed performance on unseen evaluation data.
