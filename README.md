# Agreement Is Not Confidence: Nine Preregistered Experiments on Cheap Inference for Small Open Models

**Author:** Nishant Singh (Audora Tech) · **Date:** December 2026

Paper: [`paper.md`](paper.md) (source) · [`APT-LX-paper.pdf`](APT-LX-paper.pdf) (compiled, 12 pages) · [`paper.html`](paper.html)

This repository holds the paper, its build, and the reproducibility bundle for it. The question the
paper asks: can a small open model on commodity hardware reach the accuracy of a much larger model by
spending its compute more cleverly? Nine preregistered experiments on GSM8K, run on one CPU core with
no GPU and no paid API, with a free 550B-parameter API model as the large arm, answer it for the
strategies tested: no. Agreement between cheap runs is not the same thing as confidence in them.

The finding the paper leads with is a negative one for routing. An agreement router that kept the
cheap answer whenever two program-aided runs matched scored 88 of 100 against 91 for the large model
alone while making 34 large-model calls; on 100 fresh questions it fell to 75 of 99 against 84
(p = 0.022). The agreement rate barely moved (66% to 63.6%) while the accuracy of agreement fell from
87.9% to 71.4%. A routing rule built on self-agreement inherits that signal's calibration, and the
calibration did not transfer across question sets.

## What the artefacts in this repository establish

- **The question sets are rebuildable and checked.** `repro/manifest.jsonl` holds 345 rows, one per
  question slot, with split, row index, SHA-256 of the question text and the gold answer.
  `repro/verify_sets.py` rebuilds every set from its seed and compares it to the manifest. It needs no
  network and no packages.
- **Every statistic follows from the recorded counts.** `repro/results.json` carries every arm with its
  accuracy, 95% Wilson interval, generated tokens and tokens per correct answer, plus every paired
  comparison with its recomputed exact sign-test p-value. Each number in the paper's tables comes from
  that file.
- **The preregistration is on record.** `repro/PREREG.md` is the plan of record, with ten amendments,
  their timestamps and the reason for each change. Every amendment was written before the run it
  changed.
- **The local arms reproduce.** Appendix E re-ran the Experiment 8 arms on the same 100 questions while
  saving one JSON line per question (`repro/rerun_p1.jsonl`, 501 rows). The two PAL arms reproduce to
  the question and the token (67/100 with 5,312 tokens; 68/100 with 5,541), the concise-prompt arm
  reproduces exactly (61/100, 9,387 tokens), and the 1.5B chain-of-thought arm lands within three
  questions and one percent of tokens (73/100, 21,264 tokens against 76 and 21,423).

## What is reconstructed, and what cannot be checked today

Nothing in this paper is simulated. There are no synthetic runs, no modelled or extrapolated numbers,
and no arm whose results were estimated rather than measured. What exists is a reconstruction of the
working files, and it is worth stating exactly what that means:

- **The code and the preregistration log were recovered from the run transcript.** The sandbox that
  ran the experiments was recycled. `repro/code/` is the scripts as issued, with the in-place edits
  recorded in the transcript described in `repro/README.md`; `repro/PREREG.md` was rebuilt from the
  transcript, with the two entries that were edited in place marked as reconstructed.
- **The per-question outputs of the original runs are gone.** The aggregate counts behind Tables 2 to 8
  were transcribed from the run reports at the time, and every statistic was recomputed from those
  paired counts. The per-question model answers for the original runs were never copied out of the
  sandbox and are not in this repository. Per-question records exist only for the Appendix E re-run.
- **The large-model arm is the one number that is not directly comparable across runs.** The free
  endpoint answered 89 of 100 questions in the re-run and was correct on 82 of those, against 91 of
  100 in the original, which did not record its failure count. The difference mixes accuracy with
  availability, and the paper says so rather than reading it as a change in the model.
- **A full re-run is possible and is the check that settles the rest.** One CPU core, roughly 15 to 20
  hours for the local arms, plus about 200 free-tier API calls spread over several hours. Instructions
  and the exact model files are in `repro/README.md`.

## What the paper does not claim

- It does not claim a new method, a state-of-the-art number, or a win over any frontier model.
- It does not claim that cascades, program-aided answering or speculative decoding are bad ideas in
  general. It reports what happened on one CPU core, with one model family, at sample sizes between 15
  and 100 questions, and it flags where those sizes cannot support the inference a reader might want.
- It does not claim that the free API model is stable. It is not pinned, may be retuned by its
  provider, and its free tier may disappear.
- It does not claim a measurement of the routing signal's calibration in general. It reports one
  signal's calibration failing to transfer from one set of 100 questions to another, which is the
  reason to measure that calibration before trusting a router.

## Check the question sets in one command

```
python3 repro/verify_sets.py
```

Expected output: every set `MATCH`, overlaps of 1 (Test C and D), 6 (Test C and E) and 1 (Test E and
F), and 317 distinct test questions. If any line says `MISMATCH`, the manifest and the seeds disagree
and the manifest should not be trusted.

## Layout

| Path | What it is |
|---|---|
| `paper.md` | Paper source. |
| `APT-LX-paper.pdf` | Compiled paper, 12 pages including Appendix E. |
| `paper.html`, `paper.css` | Self-contained HTML build of the same text. |
| `figs/` | The three figures, as used in the PDF. |
| `build.sh`, `fix_lists.py`, `add_page_numbers.py` | The build: pandoc to HTML, wkhtmltopdf to PDF, then page numbers. |
| `appendix_e.md` | Appendix E, the re-run with per-question records. |
| `repro/PREREG.md` | The plan of record and all ten amendments. |
| `repro/manifest.jsonl` | 345 question slots with SHA-256 of the question text and the gold answer. |
| `repro/verify_sets.py` | Rebuilds every set from its seed and checks it against the manifest. |
| `repro/results.json` | Every arm and every paired comparison, with intervals and p-values. |
| `repro/code/` | The run scripts and the analysis scripts. |
| `repro/rerun_p1.jsonl` | Appendix E re-run: one JSON line per question, 501 rows. |

## Licence

- Code (`repro/code/`, `repro/verify_sets.py`, `build.sh`, `fix_lists.py`, `add_page_numbers.py`) is
  under the MIT licence, see [`LICENSE`](LICENSE).
- The paper and its figures (`paper.md`, `paper.html`, `paper.css`, `APT-LX-paper.pdf`, `appendix_e.md`,
  `figs/`) are under Creative Commons Attribution 4.0 International (CC BY 4.0), see
  [`LICENSE-paper.txt`](LICENSE-paper.txt).
- The GSM8K questions are not redistributed here; the manifest carries their hashes and the scripts
  fetch them from the `openai/gsm8k` dataset, which is MIT licensed.

## Citation

Singh, N. (2026). *Agreement Is Not Confidence: Nine Preregistered Experiments on Cheap Inference for
Small Open Models*. Audora Tech. See [`CITATION.cff`](CITATION.cff).
