# APT-LX preregistration log

This file is the plan of record for the experiments in the paper. It was written before each run
and amended in place as plans changed; the entries below are in the order they were written.

**How this file was reconstructed.** The original `PREREG.md` lived in the run sandbox, which was
recycled after the runs finished. The text below was recovered from the run transcript, where each
write and each amendment appears verbatim. Amendments 1 and 2 were made by editing lines in place
rather than appending, so they are recorded here as entries reconstructed from those edits and from
the reports sent at the time. Nothing has been reworded except to mark the two reconstructed entries
and to fix the line breaks.

---

## Original plan (2026-12-05 22:06 IST, written before any test run)

Models: Qwen2.5-0.5B-Instruct Q4_K_M (fast), Qwen2.5-1.5B-Instruct Q4_K_M (deep), llama.cpp CPU,
greedy, max 300 tokens.

Data: GSM8K main. Calibration: 60 train questions (seed 555). Test: 100 test questions
(seed 20261205), disjoint from calibration. Gold never used in routing.

Gates (all escalate the lowest-confidence 40% of test questions, threshold = 60th-percentile-style
cut set on TRAIN score distribution, not on test):

- G1 (v1, as in the Nov 22 draft): mean token logprob of the fast answer.
- G2 (v2 formula): logistic regression on train: P(correct) = sigmoid(w0 + w1*meanlp + w2*finalNumLP
  + w3*log(len)), where finalNumLP is the minimum logprob over the final-answer number tokens.
  Escalate if P is below the train 40th percentile.
- G3 control: random 40% escalation (seeded).

Metrics: accuracy per arm versus 1.5B alone, generated tokens (fast + escalated deep; fast tokens
count for all), exact McNemar versus deep alone. Report whatever happens.

## Amendment 1 (2026-12-05 22:10 IST) — reconstructed

Sizes cut from 60 calibration and 100 test to 30 calibration and 50 test. Reason: measured
throughput of about 4.3 tokens per second on one core, so the planned run would have taken more
than four hours. Made before any test row was scored.

## Amendment 2 (2026-12-05 23:31 IST) — reconstructed

Sizes cut again to 20 calibration and 30 test, for the same reason. Made before any test row was
scored. The cuts mean the cascade experiment is only able to detect a large effect; the paper says
so where the result is reported.

## Amendment 3 (2026-12-06 00:55 IST, before any test analysis)

Seven test fast rows existed but were not looked at. Fourteen gate variants were scored on the 20
calibration rows by leave-one-out AUROC for predicting fast-model correctness (`select_train.py`):
neglen 0.932, numlp 0.854, numlp+neglen 0.771, meanlp+numlp+neglen 0.771, hitcap 0.771,
numlp+neglen+hitcap 0.74, neglen+hitcap 0.708, meanlp+neglen+hitcap 0.708, meanlp+neglen 0.698,
numlp+hitcap 0.573, meanlp+numlp+hitcap 0.573, meanlp+hitcap 0.573, meanlp 0.438 (the old v1 gate,
worse than chance on train), meanlp+numlp 0.0 (leave-one-out artifact). Fourteen variants on n = 20
means the best one is likely optimistic.

Final choice G*: escalate when the fast answer's generated length is above the train 60th percentile
of length (about 40% escalation). Reported against G1 (meanlp), G2 (logistic of meanlp+numlp+log
len), G3 random, fast only, and deep only, using the test rows once.

## Experiment 3 (2026-12-06 ~09:05 IST)

Idea: instead of routing, make the deep model cheaper with one pre-specified concise prompt ("Solve
briefly: write only the key calculations, no explanation. End with 'Answer: <number>'") against the
standard prompt. Questions: the test sample (seed 20261205) items 30 to 59, disjoint from the
Experiment 2 test set. Both prompts, greedy, 300-token cap. Metrics: correct out of 30, generated
tokens, cap hits, paired counts. One variant, no tuning. n = 30, so low confidence.

## Experiment 4 (2026-12-06 09:23 IST, confirmatory for Experiment 3)

Same model, same two prompts unchanged, cap raised to 500 tokens, 100 fresh GSM8K test questions
drawn with seed 20261206 excluding all ids used in Experiments 2 and 3. Metrics: correct, generated
tokens, cap hits, paired counts, exact sign-test p. No tuning; report whatever happens.

## Experiment 5 (2026-12-06 10:25 IST)

The claim tested is speed only: under greedy decoding, speculative decoding should not change the
output. Qwen2.5-1.5B Q4 target on one CPU core, 15 GSM8K test questions (seed 20261207, excluding
earlier ids), standard prompt, greedy, 300-token cap. Arms: (A) plain; (B) prompt-lookup decoding
(llama-cpp-python `LlamaPromptLookupDecoding`, 10 draft tokens); (C) draft model Qwen2.5-0.5B Q4,
4 draft tokens. Metrics: generated tokens per second per arm, identical-output rate versus A,
accuracy. Arms interleaved per question to cancel machine drift. No tuning of k. Report whatever
happens, including slower.

## Experiment 5 final (15 questions)

Plain 7.71 tokens/s, 11/15 correct; prompt lookup 3.12 tokens/s, 11/15; 0.5B draft 3.59 tokens/s,
11/15. The speculative arms were 2.1 to 2.5 times slower on one CPU core, and text was identical to
plain on only 3/15 and 4/15.

## Experiment 6 (2026-12-06 11:15 IST)

Question: at roughly equal wall clock, does a majority vote of k = 3 samples from the 0.5B model
(temperature 0.7, standard prompt, 300 cap) beat one greedy answer from the 1.5B model? Fresh 50
GSM8K test questions (seed 20261208, excluding earlier ids). Arms: S = 1.5B greedy; V = 0.5B times
3 sampled, majority of extracted answers, ties to the first. Also report 0.5B greedy. Metrics:
correct, total seconds per arm, so the compute comparison is explicit. No tuning. n = 50.

## Experiment 7 (2026-12-06 12:27 IST)

Program-aided answering (PAL, Gao et al. 2022). Qwen2.5-1.5B writes a short Python function instead
of prose reasoning; the code runs with a 5-second timeout in a subprocess and its return value is
the answer. One fixed prompt with one fixed worked example, not taken from the test set, greedy,
300 cap, no tuning. The same 100 questions as Experiment 4 (seed 20261206, excluding earlier ids),
so the comparison against Experiment 4 chain-of-thought (76/100, 21,423 tokens) is paired. Primary:
PAL accuracy and tokens. Secondary, declared now: PAL with fallback to the Experiment 4 CoT answer
when the code errors, times out, or returns a non-number (tokens = PAL + CoT tokens only for
fallback questions). Report whatever happens.

## Experiment 8 (2026-12-06 12:40 IST)

Declared before running. Second PAL run (PAL2) on the same 100 questions with a different fixed
worked example and slightly different instruction (`run8.py`). Rule: if PAL1 (Experiment 7) and
PAL2 numeric answers agree within 1e-6, use it; otherwise, or if either failed, use the Experiment 4
standard CoT answer. Tokens = PAL1 + PAL2 + CoT tokens for the disagreement questions only. Compare
with CoT alone (76/100, 21,423) and PAL1 (67/100, 5,312). Note: PAL versus the concise prompt paired
sign test was 20 better and 14 worse, p = 0.39, not significant.

## Experiment 9 (2026-12-06 19:45 IST)

Agreement-routed system with a free large model. Free resource used: Kilo Gateway anonymous free
model `nvidia/nemotron-3-ultra-550b-a55b:free`
(`https://api.kilo.ai/api/gateway/chat/completions`, no key, no account, public GSM8K questions
only). Plan: (1) run the large model on the same 100 questions as Experiments 4, 7 and 8, standard
CoT prompt, temperature 0, max_tokens 1200, recording completion tokens; (2) router = if the two
PAL answers agree, use the small-model PAL answer, otherwise use the large model's answer. Report:
large model alone correct and tokens; router correct, number of large-model calls, large-model
tokens used (only for escalated questions), small tokens; paired versus 1.5B CoT (76/100) and
versus the large model alone. No tuning of the rule. Caveats to report: free-model terms and
logging, rate limits (200 per hour per IP), the model may change.

## Experiment 10 (2026-12-06 19:48 IST)

Confirmation of the agreement router on 100 fresh questions. Replicates Experiments 7, 8 and 9 on
questions never used: seed 20261209, 100 questions excluding all earlier ids, including the
Experiment 4/7/8/9 set. Same two PAL prompts unchanged, same large-model call as Experiment 9, same
standard CoT 1.5B baseline with a 500-token cap, same rule. The headline claim is allowed only if
it holds on this fresh set. Report: router correct and large-call fraction versus the large model
alone and versus 1.5B CoT.
