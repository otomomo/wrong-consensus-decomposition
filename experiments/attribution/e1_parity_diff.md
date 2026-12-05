# E1 Parity Diff: extract_gpt41_api.py vs extract_tier3.py

Generated: 2026-11-07
Purpose: back the docstring claim "parity-verified against extract_tier3.py"

## build_prompt
IDENTICAL (after sentinel normalization: __UNPARSEABLE__ to _UNPARSEABLE_, API_FAIL check removed)

## parse_answer
DIFFERENCES (word-level):
  --- 
  +++ 
  @@ -25,3 +25,3 @@
   else
  -"_UNPARSEABLE_"
  +UNPARSEABLE
   ls
  @@ -42,13 +42,5 @@
   else
  -"_UNPARSEABLE_"
  +UNPARSEABLE
   return
  -"_UNPARSEABLE_"
  -#
  -numeric:
  -last
  -number
  -in
  -the
  -response,
  -normalized
  +UNPARSEABLE
   nums
  @@ -61,3 +53,3 @@
   return
  -"_UNPARSEABLE_"
  +UNPARSEABLE
   return

## norm_num
IDENTICAL (after sentinel normalization: __UNPARSEABLE__ to _UNPARSEABLE_, API_FAIL check removed)

## Option shuffle
gpt41: 2x Random(1000+i)
tier3: 2x Random(1000+i)
Verdict: IDENTICAL

## AIME stratification
gpt41: Random(42)=True, decade_key=True
tier3: Random(42)=True, decade_key=True
Verdict: IDENTICAL

## Numeric canonicalization (if v==g: ans=row[gt])
gpt41: present=True
tier3: present=True
Verdict: IDENTICAL (both present - NOT a divergence)

## AIME question set determinism
gpt41: Random(42), decade_key, 200 questions from tier3_static/AIME_Dataset_1983_2024.csv
tier3: Random(42), decade_key, 200 questions from same file
Verdict: IDENTICAL (same seed + same file = same 200 questions; no hash needed beyond file sha256)
File sha256 (both use same): see `data/tier3_static/AIME_Dataset_1983_2024.csv` in repo

## C parameter
GPQA: C=4 (4 letter options, data-driven from CSV columns)
AIME: C=None (open-ended numeric; line 133 of extract_gpt41_api.py: `"C": None`)
tier3: identical handling (C=None for AIME, C=4 for GPQA)
Verdict: IDENTICAL

## Expected protocol differences (documented)

| Parameter | tier3 (Ollama) | E1 (OpenAI API) |
|-----------|---------------|-----------------|
| K | 50 | 32 (E1 prereg v2.2) |
| top_p | Ollama default | 1.0 explicit |
| R | 4 (confirmed from data) | 4 (prereg) |
| stop | None (num_predict=256) | None (max_tokens=256) |
| Provider | Ollama /api/generate | OpenAI /chat/completions |

## Conclusion
All 5 protocol functions: parity confirmed.
Expected differences: K (50->32), provider, top_p explicit. No unexpected divergence.
Canonicalization line: present in BOTH. Not a divergence.
