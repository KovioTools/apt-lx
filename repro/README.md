# APT-LX reproducibility bundle

Everything here supports the paper `../APT-LX-paper.pdf` and `../paper.md`. It is the released
bundle for that paper; the caveats below say what could be recovered and what could not.

## What is here

| File | What it is |
|---|---|
| `PREREG.md` | The plan of record: original plan plus ten amendments, with timestamps and reasons. |
| `manifest.jsonl` | 345 rows, one per question slot: experiment, split, row index, SHA-256 of the question text, gold answer. |
| `verify_sets.py` | Rebuilds every question set from its seed, checks it against the manifest, prints the set map and overlaps. No network, no packages. |
| `results.json` | Every arm with accuracy, 95% Wilson interval, tokens, tokens per correct answer, plus every paired comparison with its recomputed exact sign-test p-value. |
| `code/` | The run scripts and the analysis scripts. |

## Check the question sets in one command

```
python3 verify_sets.py
```

Expected output: every set `MATCH`, overlaps of 1 (Test C and D), 6 (Test C and E) and 1 (Test E
and F), and 317 distinct test questions. If any line says `MISMATCH`, the manifest and the seeds
disagree and the manifest should not be trusted.

To check the rows themselves, download `openai/gsm8k` (config `main`) and compare
`sha256(question)` for the row at the given index in the given split.

## Re-running the experiments

Requirements: Python 3, `llama-cpp-python` with CPU wheels, the two GGUF models below, about 2 GB of
RAM, and network access to the HuggingFace datasets server for the questions.

- `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, file `qwen2.5-0.5b-instruct-q4_k_m.gguf`, saved as
  `/tmp/models/q05.gguf`
- `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`, saved as
  `/tmp/models/q15.gguf`

Scripts write to `/downloads/aptlx3/data/`. That path is hard-coded from the original sandbox;
change `OUT` in `run.py` and the `out=` lines in the other scripts if you run elsewhere. The
large-model arms in `run9.py`, `run10_big.py` call the free Kilo gateway endpoint and need no key.

Order: `run.py` (cascade), `run3.py`, `run4.py`, `run5.py`, `run6.py`, `run7.py`, `run8.py`,
`run9.py`, then `run10_pal1.py`, `run10_pal2.py`, `run10_big.py`, `run10_cot.py` (or `chain10.sh`
for the last three). Analysis: `select_train.py`, `analyze.py`, `ana9.py 9`, `ana9.py 10`.

## How these files relate to what actually ran

The sandbox that ran the experiments was recycled, so the scripts here were recovered from the run
transcript. Three things to know before treating them as byte-identical to the executed versions:

1. `run.py` was edited in place at run time. The recovered file is the version as first written.
   The edits were: cast `c["logprob"]` to `float` (a type error on the first run), then cut the
   training sample to `[:30]` and the test sample to `[:50]`, then to `[:20]` and `[:30]`. The
   final sampling lines are the ones `verify_sets.py` reproduces.
2. `analyze.py` here includes the Amendment 3 patch that adds the length gate (`s3`, `t3`) and its
   arm. That patch was applied to the running copy by a small Python edit recorded in the
   transcript; it is already applied in this file.
3. `run8.py`, `run10_pal1.py` and `run10_pal2.py` were produced at run time by transforming
   `run7.py` (different worked example, different output filenames, and for Experiment 10 the
   exclusion of the Experiment 4 question set). They are regenerated here by applying exactly those
   transformations, so they match what ran.

`keep.sh` is included only for completeness; it was unreliable and the runs were driven directly.

## What is missing

The per-question output files (`data/*.jsonl`: the model's answer, token count and timing for each
question) were in the sandbox and are gone. The aggregate counts in the paper were transcribed from
the run reports at the time, and every statistic in the paper was recomputed from the paired counts
in those reports (`results.json`). The question sets are rebuildable and verified; the per-question
model outputs are not recoverable.

A full re-run takes roughly 15 to 20 hours of wall clock on one CPU core for the local arms, plus
about 400 free-tier API calls for the large-model arms.
