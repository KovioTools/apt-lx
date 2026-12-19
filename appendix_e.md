## Appendix E: The same arms again, with per-question records

The original runs kept only their aggregate reports; the sandboxes that produced them were recycled before the per-question files were copied out. This appendix reports a re-run of the Experiment 8 arms on the same 100 questions of Test C, this time saving one JSON line per question as it finished. The question set is identical because it is regenerated from a fixed seed (see the manifest in the bundle). What the re-run can establish is that the aggregate numbers reproduce. What it cannot establish is per-question agreement with the original run, because those records no longer exist.

| Arm | Attempted | Completed | Correct | Accuracy (completed) | Generated tokens | Tokens / question | Wall clock (s/question) |
|---|---|---|---|---|---|---|---|
| Free 550B model, chain-of-thought | 100 | 89 | 82 | 92.1% (84.6-96.1%) | 40,122 | 451 | 51.2 |
| 1.5B chain-of-thought | 100 | 100 | 73 | 73.0% (63.6-80.7%) | 21,264 | 213 | 29.3 |
| PAL run 1 (0.5B) | 100 | 99 | 67 | 67.7% (58.0-76.1%) | 5,312 | 54 | 11.1 |
| PAL run 2 (0.5B) | 100 | 99 | 68 | 68.7% (59.0-77.0%) | 5,541 | 56 | 11.6 |
| 1.5B brief-answer (Appendix E arm) | 100 | 100 | 61 | 61.0% (51.2-70.0%) | 9,387 | 94 | 16.6 |

### What reproduced

- Free 550B model, chain-of-thought: 82/89 correct against 91/100 in the original; 40,122 generated tokens against 46,917 (-6,795). 11 of 100 questions failed after the retry budget and produced no answer; the original run did not record its failure count, so its 91/100 may include failures too.
- 1.5B chain-of-thought: 73/100 correct against 76/100 in the original; 21,264 generated tokens against 21,423 (-159).
  1 generation(s) in this arm hit the token cap.
- PAL run 1 (0.5B): 67/99 correct against 67/100 in the original; 5,312 generated tokens against 5,312 (+0). 1 of 100 questions failed after the retry budget and produced no answer; the original run did not record its failure count, so its 67/100 may include failures too.
- PAL run 2 (0.5B): 68/99 correct against 68/100 in the original; 5,541 generated tokens against 5,541 (+0). 1 of 100 questions failed after the retry budget and produced no answer; the original run did not record its failure count, so its 68/100 may include failures too.
  1 generation(s) in this arm hit the token cap.

Greedy decoding on a fixed local model is deterministic. Both PAL arms reproduce their correct counts and their token totals exactly, 67 of 100 with 5,312 tokens and 68 of 100 with 5,541, although in each arm one question never returned an answer and is counted wrong, so each completed 99 of 100, and the chain-of-thought arm lands within three questions and one percent of tokens of the original, 73 of 100 and 21,264 against 76 and 21,423. The concise-prompt arm reproduces to the question and the token: 61 of 100 and 9,387. On this evidence the numbers printed for the local arms are what the pipeline produces, and the per-question records behind them now exist.

The large-model arm is the one that needs care. It answered 89 of the 100 questions and was correct on 82 of those, 92.1%, against 91 of 100 in the original. Those two numbers are not directly comparable. The original run kept no completion count, so we do not know how many of its 100 questions failed and were scored wrong, and the re-run's 82 of 100 includes eleven questions lost to availability after eight retries. The re-run is therefore not evidence that the model was retuned or got worse, and it is equally not evidence that it did not: the aggregate difference mixes accuracy with availability in proportions we cannot separate from the records that survive. Settling it needs a run that records failures as well as answers, which the original did not do. Until then, any comparison against a free endpoint should report its completion rate next to its accuracy, because on this one the completion rate moved by a tenth of the question set on its own.

The concise-prompt arm is here because it shares the question set with Experiment 3; it is not part of the router comparison. Every row of every arm, with the generated text, is in rerun_p1.jsonl in the bundle.
