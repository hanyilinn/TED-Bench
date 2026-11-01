# S6 evidence: pre-fix fine-tuning corpus splits

These `p*.json` / `splits.json` files were produced by
`build_ft_corpus.py` **before** the S6 fix (2026-09-11).

The defect: `uu.setup_seed(seed)` was called once before the parts loop, but
`get_split_index` -> `random.shuffle` consumes global RNG state, so every
part's split depended on its position in the `--parts` list.  The corpus was
built with `--parts $(seq 1 45)` in one invocation.

Measured against the published grid manifests
(`results_emotion_artifact5/dep/dep_*/manifest.json` `split_meta`), via
`analysis_emotion_artifact_eval/emotion_mi_parity/verify_split_seeding.py`:

  * once-per-loop discipline (this corpus, parts 1..45 sequential): 1/9 parts
    matched the manifest
  * per-part re-seed discipline (the grid, `run_artifact_split.py`): 9/9 matched

Consequence: **43 of 45 corpora include the part's TEST trials** in the
fine-tuning clean set, violating the objective's red line that the FT corpus
comes only from the classifier-train partition.  Numbers produced with these
corpora (the `ft_p*` / EOG45 / idea-2 results) are therefore test-trial-adapted
and must be treated as optimistic until re-run with the fixed builder.

`p1.json` is correct even pre-fix (part 1 is the first draw).
