---
title: "Agreement Is Not Confidence: Nine Preregistered Experiments on Cheap Inference for Small Open Models"
author: "Nishant Singh (Audora Tech)"
date: "December 2026"
---

::: abstract
Can a small open model on commodity hardware reach the accuracy of a much larger model by spending its compute more cleverly? Nine preregistered experiments on GSM8K, run on one CPU core with no GPU and no paid API, with a free 550B-parameter API model as the large arm, give a firm answer for the strategies we tested: no. A confidence-gated cascade between a 0.5B and a 1.5B model does not pay. Every cascade arm scored below the 1.5B model alone and spent more tokens, because the fast model's tokens are spent on every question before any escalation happens. Prompt compression is a price, not a saving: a concise instruction cut generated tokens by 56% and accuracy by 15 points (76 vs 61 of 100, p = 0.0015). Speculative decoding loses on a single core at 2.1 to 2.5 times slower, because verification costs more than the draft tokens save. Program-aided answering is the one genuine trade: 4.0x fewer generated tokens for 9 points of accuracy (67 vs 76 of 100, p = 0.09).

The central finding is that agreement is not confidence. An agreement router that kept the cheap answer whenever two program-aided runs matched scored 88 of 100 against 91 for the large model alone while making only 34 large-model calls; on fresh questions it fell to 75 of 99 against 84 (p = 0.022). The agreement rate barely moved, from 66% to 63.6%, while accuracy when the runs agreed fell from 87.9% to 71.4%. A routing rule built on self-agreement inherits that signal's calibration, and the calibration does not transfer across question sets. Selecting a confidence gate showed the same failure mode from the other direction: the best of 14 variants on 20 calibration questions reached AUROC 0.93 in calibration and 0.70 on test. We release the preregistration log, the run scripts, and a 345-row question manifest with SHA-256 hashes so that every question used can be rebuilt from its seed.
:::


## 1. Introduction

Products built without an inference budget face a specific question. A small open model can run on the server you already have, for free, forever. A much larger model exists behind a free API tier, but it is rate limited and its terms can change under you. The obvious move is to use the small model by default and call the large one only when the small model is unsure. If that worked, it would convert a rate limit into a quality knob.

This paper reports nine preregistered experiments testing that move and six other ways to get more accuracy per unit of compute. Every one of them ran on one CPU core with no GPU and no paid API, and every one was written down before it ran. Together they answer a narrower question than the one we started with, and they answer it firmly: on this hardware, spending compute more cleverly does not buy accuracy, and the signals we use to decide when to spend more are far less reliable than they look.

The project started from an owner-supplied report, "APT-LX on a Large Language Model: GSM8K API-Level Test" (22 November 2026). That report described a small-first wrapper over paid GPT tiers: a direct baseline at 26 of 64 correct, the wrapper at 14 of 64, and an estimated 53% lower test-call cost. The report states plainly that it is an orchestration wrapper and not an implementation of the underlying architecture. Its companion reproducibility bundle was never available to us, so we did not rerun it, and no number from it is used in any analysis below. It is the reason the question was asked, not evidence for an answer.

Every number in the tables comes from a run that happened and was recorded at the time. Section 8 states which numbers can be audited from saved artefacts and which cannot; the local arms are being re-run with one JSON line saved per question so those records can be restored.

### Contributions

1. A preregistered study of five families of cheap-inference strategies under a fixed hardware budget, with the plans, the amendments to those plans, and the analysis code retained (Sections 5 and 9).
2. A decisive answer for confidence-gated cascades: a 0.5B to 1.5B cascade does not match the 1.5B model at any accuracy point, three different gates land within three questions of a random escalation control on 30 test questions, and the token accounting explains why (Section 5.1, Figure 1).
3. A quantified cost and accuracy trade-off for program-aided answering on a small model: 4.0x fewer generated tokens for 9 points of accuracy, which is a trade-off rather than an improvement (Sections 5.5 and 5.6).
4. The central finding, that agreement is not confidence: an agreement router that looked strong on its first 100 questions lost both significance and 9 points of accuracy on 100 fresh ones, with the agreement rate unchanged and the accuracy of agreement collapsing (Section 5.8, Figure 3).
5. A reproducibility artefact that survives the loss of the raw outputs: a seed-to-row manifest with hashes for all 345 question slots, and a script that rebuilds every set and checks it (Section 4).

### What this paper does not claim

It does not claim a new method, a state-of-the-art number, or a win over any frontier model. It does not claim that cascades, program-aided answering, or speculative decoding are bad ideas in general. It reports what happened on one CPU core with one model family at sample sizes between 15 and 100 questions, and it flags where those sample sizes cannot support the inference a reader might want to draw.

## 2. Related work

**Cheap-first cascades.** FrugalGPT [4] established the pattern we test: send every query to a cheap model, score the answer, and escalate only the ones that look bad. The reported gains there come from a learned scorer and a large, well-resourced deployment. We test the same pattern with a much weaker fast model and a calibration set of 20 questions.

**Program-aided answering.** PAL [3] has the model write code instead of prose reasoning and executes the code to get the answer. It is attractive in our setting because generated tokens are the scarce resource, and code is short.

**Speculative decoding.** Leviathan et al. [5] show that a small draft model can accelerate a large target model without changing its output distribution. The method assumes the target forward pass is expensive relative to draft generation and that the hardware has spare capacity. Both assumptions are questionable on one CPU core, which is why we measured rather than assumed.

**Self-consistency.** Wang et al. [6] show that sampling several reasoning paths and taking a majority vote improves accuracy. It costs proportionally more compute, so we test it against a single call to a model twice the size at a comparable wall clock.

**Chain-of-thought and the benchmark.** Wei et al. [1] established chain-of-thought prompting, which is the baseline prompt throughout. GSM8K [7] is a set of grade-school math word problems with a single numeric answer, which makes exact-match scoring unambiguous. Models are Qwen2.5 [2] in 4-bit GGUF form.

## 3. Experimental setup

### 3.1 Hardware and models

All local inference ran on a single-core CPU container with about 2 GB of RAM, no GPU, and no swap worth relying on. Measured throughput was 4 to 8 generated tokens per second for the 1.5B model and roughly 4.5 for the 0.5B model, so a 100-question run at a 500-token cap is a multi-hour job. This budget is the entire point of the study: it is the hardware a zero-budget deployment actually has.

Local arms used Qwen2.5-0.5B-Instruct (Q4_K_M GGUF) as the fast model and Qwen2.5-1.5B-Instruct (Q4_K_M GGUF) as the deep model, served by llama.cpp through llama-cpp-python with `n_threads=1`, context windows of 768 to 1024 tokens, and greedy decoding unless stated.

The large arm was `nvidia/nemotron-3-ultra-550b-a55b:free` reached through the Kilo gateway's anonymous endpoint, with temperature 0 and a 1200-token cap. No account, key, or card was used. The provider's free tier is rate limited to roughly 200 requests per hour per IP, may log prompts, and may change or remove the model without notice. Only public GSM8K questions were sent to it.

### 3.2 Prompts

- **Standard chain-of-thought:** the question followed by "Solve step by step. End with 'Answer: \<number>'."
- **Concise:** the question followed by "Solve briefly: write only the key calculations, no explanation. End with 'Answer: \<number>'."
- **PAL run 1:** one fixed worked example (a shop pricing question, written by us and not taken from the test set), then the instruction to write a short Python function `solve()` returning the final number, in one code block.
- **PAL run 2:** the same structure with a different fixed worked example (boxes of apples), different variable names, and slightly different instruction wording.

The two PAL prompts differ on purpose. Their disagreement is the signal the router in Section 5.7 uses.

### 3.3 Scoring

The gold answer is the text after `####` in the GSM8K answer field. A predicted answer is the last numeric token sequence after the last occurrence of `Answer:`, falling back to the last number in the response. A prediction counts as correct only if it matches the gold value within 1e-6. Answers that fail to parse count as wrong, and we do not exclude them.

For PAL, the generated function runs in a subprocess with a 5-second timeout; a non-zero exit, a timeout, or a non-numeric return counts as a failed answer, and a failed answer counts as wrong.

### 3.4 Statistics

Paired comparisons use an exact two-sided sign test on discordant pairs, computed as a binomial test with p = 0.5. Accuracies carry 95% Wilson intervals. We did not correct for multiple comparisons across experiments, because each experiment had a single declared primary comparison and the paper reports all of them, significant or not.

The sample sizes are small and this matters. With 30 questions, if 12 are discordant, the test needs a 10-to-2 split to reach p < 0.05, which corresponds to a 27-point accuracy gap. A study at this size can only detect a large effect, and we treat every non-significant result in Section 5.1 and 5.2 as "not established either way" rather than as evidence of no difference.

### 3.5 Preregistration protocol

A plan file was written before each run and appended to, with timestamps, as the plan changed. The original plan, the amendments, and the reason for each amendment are in the bundle (Appendix A summarises them). Two rules mattered in practice:

- **Tune on train, score once on test.** For the cascade, gate variants were ranked by leave-one-out AUROC on 20 calibration questions, one variant was chosen, and that choice was scored once on 30 untouched test questions.
- **Declare secondary analyses in advance.** Where a second comparison existed (a fallback rule, an extra arm), it was written down before the run rather than chosen afterwards.

Two deviations are worth naming. First, the planned calibration and test sizes for the cascade were cut twice, from 60 and 100 down to 20 and 30, because the CPU budget made the larger sizes take days; both cuts happened before any test row was scored. Second, the 15-question speculative decoding run was kept at 15 after a partial result showed the method was slower, because reducing a preregistered sample after seeing a negative direction would be worse than the small sample.

### 3.6 What we did not control

The free API model can be swapped or retuned by its provider at any time, so the large-model arm is not a fixed baseline in the way a pinned checkpoint is. We ran the two router experiments about an hour apart on the same day, which limits but does not eliminate that risk. We used one quantization level per model and one decoding setting, so nothing here isolates quantization or sampling effects.

## 4. Question sets and reproducibility

Every experiment drew from the GSM8K `main` configuration: 7473 train rows and 1319 test rows. Sets were drawn with Python's `random.Random(seed).sample` and filtered against earlier sets. Because the raw per-question output files from the runs were lost when the execution sandbox was recycled, we rebuilt the sets from the seeds and published them as a manifest instead.

Table 1 lists the sets, their seeds and sizes, and the pairwise overlaps between them.

| Set | Split | Seed | Size | Used by |
|---|---|---:|---:|---|
| Calibration | train | 555 | 20 | Exp 1 (gate fitting) |
| Test A | test | 20261205 | 30 | Exp 1 (scored once) |
| Test B | test | 20261205 | 30 | Exp 2 |
| Test C | test | 20261206 | 100 | Exp 3, 6, 7, 8 |
| Test D | test | 20261207 | 15 | Exp 4 |
| Test E | test | 20261208 | 50 | Exp 5 |
| Test F | test | 20261209 | 100 | Exp 9 |

Table 1. Question sets. Test A and Test B are consecutive slices of the same 100-row draw. 317 distinct test questions were used across all experiments.

The overlaps are not all zero, and the preregistration language overstated the separation. Test D shares 1 question with Test C, Test E shares 6 with Test C, and Test F shares 1 with Test E. Test F shares no question with Test C, which is the property that matters for the replication in Section 5.8, since Test C is the set being replicated. The overlaps in D and E do not affect those experiments, which compare arms within a set, but a reader should know they exist rather than infer a claim of global disjointness.

`repro/verify_sets.py` regenerates all seven sets from the seeds, checks them against `repro/manifest.jsonl`, and prints the overlap table. The manifest holds 345 rows, one per question slot, each with the split, the row index, the SHA-256 of the question text, and the gold answer, so the exact rows can be checked against the public dataset without shipping it.

## 5. Experiments

Each subsection gives the question, the method, the result, and what we take the result to mean. The complete results table, including arms not discussed in the text, is Appendix B.

### 5.1 Experiment 1: confidence-gated cascade

**Question.** Does a 0.5B model plus a confidence gate that escalates the least-confident answers to a 1.5B model match the 1.5B model's accuracy at lower token cost?

**Method.** The 0.5B model answers every question with per-token log probabilities. Three gates escalate a fixed fraction to the 1.5B model: G1 uses the mean token log probability (the original APT-LX-style signal); G2 is a logistic model over mean log probability, the minimum log probability of the final-number tokens, and log length, fit on the 20 calibration questions; G\* is a length gate, escalating when the fast answer is longer than the calibration 60th percentile. Each threshold was set on the calibration set to escalate about 40% of questions. A fourth arm escalates a random 40%, averaged over 200 randomisations, as a control. Token counts include the fast model's tokens on every question plus the deep model's tokens on escalated ones.

**Result.** Table 2 and Figure 1.

| Arm | Correct / 30 | Accuracy (95% CI) | Generated tokens | Escalated |
|---|---:|---|---:|---:|
| Fast 0.5B only | 8 | 26.7% (14.2-44.4) | 8,122 | 0 |
| Random 40% control | 11.2 | 37.3% (22.4-55.1) | 10,832 | 11.9 |
| G1 mean logprob | 12 | 40.0% (24.6-57.7) | 11,735 | 15 |
| G2 logistic | 13 | 43.3% (27.4-60.8) | 12,161 | 16 |
| G\* length (final choice) | 14 | 46.7% (30.2-63.9) | 12,584 | 18 |
| Deep 1.5B only | 16 | 53.3% (36.1-69.8) | 6,865 | 30 |

Table 2. Experiment 1, 30 test questions, 300-token cap. The random control is the mean of 200 randomisations, so its count is fractional.

![Experiment 1: accuracy and generated tokens for each arm of the 0.5B to 1.5B cascade. Error bars are 95% Wilson intervals. Every cascade arm scored below the deep model alone and used more tokens.](figs/fig1_cascade.png){width=92%}

**Reading.** No cascade arm matched the 1.5B model, and every cascade arm used more tokens than the 1.5B model did. That second point is structural, not a tuning failure: the fast model's tokens are spent on all 30 questions, so the cascade starts 8,122 tokens in the hole before the deep model generates anything. The gates did beat the random control by 1 to 3 questions, but at n = 30 that gap is inside the noise the sign test can resolve, so we do not claim the gates are better than a coin flip here. The best gate versus the deep model was 1 question better and 3 worse (p = 0.63).

### 5.2 Experiments 2 and 3: prompt compression

**Question.** If the 1.5B model is asked to answer briefly, does it keep its accuracy while generating far fewer tokens?

**Method.** The same 1.5B model, same greedy decoding, two prompts: standard chain-of-thought and the concise prompt of Section 3.2. Experiment 2 used 30 questions at a 300-token cap as a pilot. Experiment 3 was the confirmatory run on 100 questions at a 500-token cap, with the prompts unchanged.

**Result.** Table 3.

| Run | Arm | Correct | Generated tokens | Cap hits |
|---|---|---:|---:|---:|
| Exp 2 (n=30) | Standard | 15 | 7,322 | 11 |
| Exp 2 (n=30) | Concise | 13 | 3,025 | 1 |
| Exp 3 (n=100) | Standard | 76 | 21,423 | 0 |
| Exp 3 (n=100) | Concise | 61 | 9,387 | 1 |

Table 3. Prompt compression. Paired comparisons: Exp 2, 0 better and 2 worse (p = 0.50); Exp 3, 2 better and 18 worse (p = 0.0015).

**Reading.** The pilot looked like a free lunch: 59% fewer tokens for 2 questions of accuracy, which is indistinguishable from noise at n = 30. The confirmatory run says otherwise. On 100 questions the concise prompt saved 56% of tokens and lost 15 points of accuracy, a significant loss. The 300-token cap in the pilot explains part of the gap: the standard arm hit the cap on 11 of 30 questions, so its accuracy was suppressed by truncation and the comparison was partly a cap artifact. With a 500-token cap the standard arm hit the cap zero times.

The cost per correct answer still favors the concise prompt, 154 tokens against 282. That is the honest form of the claim: it is a trade of accuracy for cost, useful only to someone who values the tokens more than the points.

### 5.3 Experiment 4: speculative decoding

**Question.** Does speculative decoding speed up the 1.5B model on one CPU core?

**Method.** Three arms on 15 questions, interleaved per question so machine drift hits all arms equally: plain greedy decoding; prompt-lookup decoding with 10 draft tokens; and a 0.5B draft model with 4 draft tokens. The claim under test is speed only, since speculative decoding under greedy decoding should not change the output.

**Result.** Plain decoding generated 7.71 tokens per second. Prompt lookup managed 3.12 (2.5x slower) and the draft model 3.59 (2.1x slower). All three arms scored 11 of 15. Output text matched the plain arm on only 3 of 15 questions for lookup and 4 of 15 for the draft model, which is itself worth noting: batching changes the numerics on this stack, so the "lossless" property did not hold at the level of generated text.

**Reading.** Speculative decoding assumes the verification pass is cheap relative to what it saves. On a single core with no batch headroom, verification costs more than the draft tokens save, so the method is a 2x slowdown. This is a hardware result, not a claim about the method on GPUs.

### 5.4 Experiment 5: self-consistency in the small model

**Question.** At roughly equal wall clock, does a majority vote over three samples from the 0.5B model beat one greedy answer from the 1.5B model?

**Method.** 50 questions. Three arms: 0.5B greedy; 0.5B with three samples at temperature 0.7 and a majority vote over extracted answers (ties go to the first); 1.5B greedy. Wall clock was recorded per arm.

**Result.** The 0.5B greedy arm scored 21 of 50, the vote scored 20 of 50, and the 1.5B scored 31 of 50. The vote beat the 1.5B on 3 questions and lost on 14 (p = 0.013), and it was also slower: 1,990 seconds against 1,307.

**Reading.** Voting did not improve the small model at all (21 down to 20), and it lost on both accuracy and time to the larger model. Three samples of a weak model are still three samples of a weak model. Self-consistency needs a base model whose samples are right more often than they are wrong in the same way.

### 5.5 Experiment 6: program-aided answering

**Question.** Does having the 1.5B model write and execute a short Python function instead of prose reasoning cut tokens without losing much accuracy?

**Method.** PAL prompt of Section 3.2, greedy, 300-token cap, on the same 100 questions as Experiment 3 so the comparison is paired. The primary outcome was PAL accuracy and tokens. A fallback arm (use the chain-of-thought answer when the code fails) was declared before the run.

**Result.** PAL scored 67 of 100 using 5,312 generated tokens, against 76 of 100 using 21,423 tokens for chain-of-thought. That is 4.0x fewer tokens for 9 points less accuracy, paired 7 better and 16 worse (p = 0.09). One of 100 generated programs failed to run, and the fallback arm scored the same 67 because that question was wrong either way.

**Reading.** This is the one place where a real cost saving appears, and it is a trade, not an improvement. Per correct answer, PAL costs about 79 tokens against 282 for chain-of-thought. Whether that is worth 9 points depends on what the tokens cost you. On a rate-limited free tier where a large model is the alternative, they might be.

### 5.6 Experiment 7: PAL with an agreement check

**Question.** If two PAL runs agree, is the answer reliable enough to skip the expensive path?

**Method.** A second PAL run with a different worked example and wording, on the same 100 questions, declared before running. Rule: if the two numeric answers agree, use them; otherwise use the chain-of-thought answer. Tokens count both PAL runs on every question plus chain-of-thought on disagreements.

**Result.** PAL run 2 scored 68 of 100 with 5,541 tokens and one code failure. The two runs agreed on 66 questions, and 58 of those 66 were correct, an 87.9% conditional accuracy. The hybrid scored 77 of 100 at 19,513 tokens, against 76 of 100 at 21,423 for chain-of-thought alone: 6 better, 5 worse, p = 1.0, and a 9% token saving.

**Reading.** Agreement does flag reliable answers, at 88%. But 34% of questions disagreed, and every one of them fell back to the expensive path, so the saving washes out. The hybrid is not distinguishable from chain-of-thought alone.

### 5.7 Experiment 8: agreement-routed escalation to a large model

**Question.** Can the agreement signal be used the other way: keep the cheap answer when the two PAL runs agree, and call the large model only on disagreements?

**Method.** Same 100 questions as Experiments 3, 6 and 7. The large arm answers all 100 questions with the standard prompt at temperature 0. The router keeps the PAL answer when the two PAL runs agree and otherwise takes the large model's answer. No tuning of the rule.

**Result.** Table 4 and Figure 2.

| Arm | Correct / 100 | Accuracy | Large-model tokens | Local tokens |
|---|---:|---|---:|---:|
| Free 550B model alone | 91 | 91.0% | 46,917 | 0 |
| 1.5B chain-of-thought | 76 | 76.0% | 0 | 21,423 |
| PAL run 1 | 67 | 67.0% | 0 | 5,312 |
| PAL run 2 | 68 | 68.0% | 0 | 5,541 |
| Agreement router | 88 | 88.0% | 18,854 (34 calls) | 10,853 |

Table 4. Experiment 8. Router against the 1.5B model: 18 better, 6 worse, p = 0.023. Router against the large model alone: 3 better, 6 worse, p = 0.51.


![Experiment 8: accuracy against generated tokens. The router sits between the local chain-of-thought arm and the large model, at about 40% of the large model's total generated tokens.](figs/fig2_cost_accuracy.png){width=92%}

**Reading.** On this set the router recovered most of the large model's accuracy while making 34 large-model calls instead of 100, a 60% saving in large-model tokens. It did not beat the large model, and the 3-point gap was not significant. This is a cost-efficiency claim on a single question set, and we flagged at the time that it needed a fresh-set replication before it meant anything.

### 5.8 Experiment 9: the replication

**Question.** Does the router result hold on 100 questions never used before?

**Method.** Identical prompts, identical rule, identical large model, on Test F: 100 questions with no overlap with Test C. The 1.5B chain-of-thought baseline was rerun on this set with a 500-token cap. One large-model call failed repeatedly after retries, so all arms are scored on the 99 questions where every arm has data.

**Result.** Table 5 and Figure 3.

| Arm | Correct / 99 | Accuracy | Large-model tokens | Local tokens |
|---|---:|---|---:|---:|
| Free 550B model alone | 84 | 84.8% | 50,404 | 0 |
| 1.5B chain-of-thought | 70 | 70.7% | 0 | 23,503 |
| PAL run 1 | 54 | 54.5% | 0 | 0 |
| PAL run 2 | 54 | 54.5% | 0 | 0 |
| Agreement router | 75 | 75.8% | 20,515 (36 calls) | 9,715 |

Table 5. Experiment 9, fresh questions. Router against the large model: 2 better, 11 worse, p = 0.022. Router against the 1.5B model: 19 better, 14 worse, p = 0.49.

![Experiment 9: the same four arms on fresh questions. The router that looked close to the large model in Experiment 8 fell 9 points behind it here.](figs/fig3_replication.png){width=80%}

**Reading.** The router did not replicate. It lost 9 points to the large model, significantly, and it lost the accuracy advantage over the 1.5B model as well. The 60% saving in large-model tokens did replicate almost exactly, 59.8% then 59.3%, but that saving is only interesting if the accuracy holds, and it did not.

The mechanism is visible in the components. On the fresh set, both PAL runs dropped from 67 and 68 to 54, and agreement-conditional accuracy fell from 87.9% to 71.4% on 63 agreements. The router inherits the small model's answer whenever the two runs agree, so when the small model got worse the router did too. A router built on the fast model's agreement is a bet on the fast model's competence, and that competence was not stable across question sets.

## 6. Analysis

### 6.1 Why the cascade loses

Three things go wrong at once, and only the first is obvious.

**Token accounting.** The cascade pays the fast model's tokens on every question. In Experiment 1 the fast arm used 8,122 tokens to answer all 30 questions, so the cascade begins 18% above the deep model's 6,865 tokens before escalation. Escalating 50 to 60% of questions then adds roughly 3,400 to 4,500 deep tokens. A cascade can only win on tokens if the fast model is cheap enough relative to the deep one, and 0.5B against 1.5B on one core is not a large enough ratio to absorb that.

**The fast model is too weak.** The 0.5B model answered 26.7% of the test questions correctly against 53.3% for the 1.5B. A gate can only route; it cannot create information the fast model never had. With a fast model at half the deep model's accuracy, most of the accuracy is only available by escalating most of the questions, which is the same as running the deep model.

**The calibration does not transfer.** Thresholds were set on the calibration set to escalate about 40% of questions. Actual test escalation was 50% for G1, 53% for G2, and 60% for G\*. The gates fire on answer length and confidence, and both distributions differ between a 20-question calibration sample and a 30-question test sample.

Table 6 shows the same failure mode in the gate itself: a ranking fitted on 20 calibration questions did not survive the test set.

| Gate | Calibration AUROC (20 questions, LOO) | Test AUROC (30 questions) |
|---|---:|---:|
| G\* length (selected) | 0.932 | 0.70 |
| G1 mean logprob | 0.438 | 0.81 |

Table 6. Predicting whether the fast model is correct, before and after the test set is touched. Fourteen variants were ranked on the calibration set; the best one was chosen and then scored once on test.

The variant chosen on calibration, a length gate at 0.93, was worse on test than the mean-logprob gate at 0.44 on calibration. We read this as a statement about selecting among 14 variants on 20 questions, not as a statement that length is a bad signal. The selection itself was the error.

### 6.2 What the router's failure tells us

The router is the only arm that ever looked like a free lunch, and its failure is more informative than its success. Three quantities moved between the two sets:

| Quantity | Experiment 8 | Experiment 9 |
|---|---:|---:|
| PAL accuracy (run 1) | 67.0% | 54.5% |
| Agreement rate | 66% | 63.6% |
| Accuracy when the runs agree | 87.9% | 71.4% |
| Router minus large model | -3 points (p = 0.51) | -9 points (p = 0.022) |

Table 7. The components of the router, before and after replication.

The agreement rate barely moved. What moved is how often agreement meant correct: 88% on one set, 71% on another. Any routing rule built on a confidence signal inherits the calibration of that signal, and this one was calibrated on a single 100-question draw. With 66 agreements, the 95% Wilson interval on 87.9% is roughly 77% to 94%, which does not overlap the 71.4% observed on the fresh set. That is a real shift in the signal's quality, not sampling noise, and it happened on a benchmark whose difficulty is supposed to be fixed.

### 6.3 What cost means here

Three currencies appear in this paper and they do not convert cleanly.

**Generated tokens** are what a provider bills or rate limits, so they are the right unit for the API arm. **Local tokens** are what a CPU spends, and on our hardware 1,000 tokens is roughly two to four minutes. **Wall clock** is what a user waits through. Experiment 5 is the clearest case: the vote arm and the 1.5B arm differ by 683 seconds and 11 questions of accuracy, and neither difference favors the small model.

For a deployment, the useful statement is conditional: if large-model tokens are the binding constraint, PAL at 79 tokens per correct answer is 3.6x cheaper than chain-of-thought at 282, and the router cuts large-model tokens by 60% at a cost of 3 to 9 points. Neither is free.

### 6.4 What would change the answer

The results point at three changes worth testing, none of which we ran.

A fast model closer in accuracy to the deep model would make the cascade viable, because the gate would have more to gain per escalation. A calibrated confidence signal, fit on several hundred questions rather than 20, would fix the transfer problem in Section 6.1. And a verifier that scores candidate answers, rather than a router that picks between two, is the version of this idea that FrugalGPT [4] actually reports gains for. All three cost compute we did not have.

## 7. Failure modes observed

**Truncation.** At a 300-token cap the standard chain-of-thought arm hit the cap on 11 of 30 questions, which suppresses accuracy and contaminates any comparison against a shorter-prompt arm. Raising the cap to 500 removed the problem on 100 questions. Any future run at this scale should set the cap from the observed length distribution, not from a round number.

**Code execution.** PAL generated 1 failing program in each of the two runs on 100 questions. The failure rate is low enough that a fallback rule recovered nothing.

**Answer extraction.** The extractor takes the last number after the last `Answer:` marker. Answers that ran out of tokens before writing a marker were scored from the last number in the text, which is sometimes an intermediate value. We did not measure how often, and that is a limitation of the scoring, not of the method.

**Rate limits.** The free API returned 429s for about 25 minutes during Experiment 8, and the retry logic absorbed them without writing error rows. One question in Experiment 9 exhausted its retries, which is why that experiment reports n = 99.

## 8. Limitations

1. **Sample sizes.** Between 15 and 100 questions per arm, with 20 calibration questions. Section 3.4 quantifies what that can and cannot detect. The cascade experiment in particular cannot distinguish a good gate from a mediocre one.
2. **One model family, one quantization.** Qwen2.5 at Q4_K_M. Different base models or higher precision could move every number here.
3. **One hardware profile.** A single core with no batch capacity. The speculative decoding result in particular is a statement about this hardware.
4. **One seed per experiment.** Arms were not repeated across draws, so between-set variation, which is exactly what broke the router, is not estimated anywhere.
5. **A moving large-model baseline.** The free API model is not pinned, may be retuned by its provider, and its free tier may disappear.
6. **Per-question outputs for the original runs.** The sandboxes that produced the original runs were recycled before their output files were copied out, so the per-question records behind Tables 2 to 8 are not in the bundle. The aggregate counts were transcribed from the run reports at the time and every statistic was recomputed from the paired counts in those reports. The local arms are being re-run with one JSON line saved per question as it finishes, and those records will be added to the bundle as a revision of this paper.
7. **Uncorrected multiplicity.** Nine experiments, each with one declared primary comparison, no family-wise correction.

## 9. Reproducibility

The bundle contains:

- `PREREG.md`: the plan and every amendment, with timestamps and the reason for each change.
- `code/`: the run scripts (`run.py`, `run3.py` through `run10_*.py`), the analysis scripts (`analyze.py`, `select_train.py`, `ana9.py`), and the shell drivers. These were recovered from the run transcript after the execution sandbox was recycled; they are the scripts as issued, and the sed-based edits recorded in the transcript are described in `README.md`.
- `manifest.jsonl`: 345 rows, one per question slot, with split, row index, SHA-256 of the question text, and gold answer.
- `verify_sets.py`: rebuilds every set from its seed, checks it against the manifest, and prints the overlap table.
- `results.json`: every arm and every paired comparison with its recomputed exact p-value and Wilson interval.

What can be checked today: that the seeds produce the stated rows, that the rows hash to the manifest, and that every p-value and interval in this paper follows from the paired counts by the stated test. What cannot be checked today: the per-question model outputs behind the counts themselves. The local arms are being re-run with per-question saving and will be added here as a revision.

A full re-run is possible with the same bundle and free resources. On one CPU core it takes roughly 15 to 20 hours of wall clock for the local arms plus about 200 free-tier API calls for the large-model arms, which fits inside a free tier's hourly limit only if spread over several hours.

## 10. Conclusion

On a single CPU core with free models, every cheap-inference strategy we tested either cost accuracy or failed outright. A confidence-gated cascade between a 0.5B and a 1.5B model lost to the 1.5B model on both accuracy and tokens. Compressing the prompt saved 56% of tokens for 15 points of accuracy. Speculative decoding was 2.1 to 2.5 times slower. Voting over small-model samples helped nothing. Program-aided answering gave a real 4x token saving for about 9 points of accuracy, which is the honest cost and accuracy trade-off this project found.

The finding we would most want a reader to take away is that agreement is not confidence. A router that recovered a 550B model's accuracy at a third of its calls on one set of 100 questions lost 9 points on the next 100, because the small model's agreement signal was less reliable there. Any system that routes on self-agreement is making a bet on that signal's calibration, and a single set of 100 questions does not measure it. The practical rule for this line of work is to measure the calibration of the routing signal on fresh questions before trusting the router, which is cheaper than shipping it and finding out.

## References

[1] Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., Zhou, D. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. arXiv:2201.11903, 2022.

[2] Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.

[3] Gao, L., Madaan, A., Zhou, S., Alon, U., Liu, P., Yang, Y., Callan, J., Neubig, G. PAL: Program-aided Language Models. arXiv:2211.10435, 2022.

[4] Chen, L., Zaharia, M., Zou, J. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176, 2023.

[5] Leviathan, Y., Kalman, M., Matias, Y. Fast Inference from Transformers via Speculative Decoding. arXiv:2211.17192, 2022.

[6] Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., Zhou, D. Self-Consistency Improves Chain of Thought Reasoning in Language Models. arXiv:2203.11171, 2022.

[7] Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., Schulman, J. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021.

## Appendix A: Preregistration log

Condensed from `PREREG.md`, with timestamps. Every entry was written before the run it describes.

- **2026-12-05 22:06.** Cascade plan: calibration on train (seed 555), test on test split (seed 20261205), three gates (mean logprob, logistic, random control), 40% escalation, exact McNemar against the deep model.
- **2026-12-05 22:10.** Sizes cut to 30 calibration and 50 test because of CPU throughput, before any test row was scored.
- **2026-12-05 23:31.** Sizes cut again to 20 calibration and 30 test, before any test row was scored.
- **2026-12-06 00:55.** Amendment 3: fourteen gate variants ranked by leave-one-out AUROC on the 20 calibration questions; the length gate chosen; final choice to be scored once on test. Recorded that 14 variants on n = 20 makes the best one likely optimistic.
- **2026-12-06 09:05.** Experiment 2: concise prompt against standard, 30 questions, one variant, no tuning.
- **2026-12-06 09:23.** Experiment 3: confirmatory, 100 fresh questions, 500-token cap, prompts unchanged.
- **2026-12-06 10:25.** Experiment 4: speculative decoding, speed only, 15 questions, three arms interleaved.
- **2026-12-06 11:15.** Experiment 5: equal-compute voting test, 50 fresh questions.
- **2026-12-06 12:27.** Experiment 6: PAL, 100 questions shared with Experiment 3 for pairing, fallback arm declared.
- **2026-12-06 12:40.** Experiment 7: PAL run 2 with a different example, agreement rule and CoT fallback declared before running.
- **2026-12-06 19:45.** Experiment 8: agreement router with the free large model, rule fixed, no tuning.
- **2026-12-06 19:48.** Experiment 9: replication on 100 fresh questions, with the explicit statement that the headline claim is allowed only if it holds on the fresh set.

## Appendix B: Complete results

| Exp | Arm | Correct / n | Accuracy (95% CI) | Generated tokens | Tokens per correct |
|---|---|---:|---|---:|---:|
| 1 | Fast 0.5B only | 8 / 30 | 26.7% (14.2-44.4) | 8,122 | 1,015 |
| 1 | Random 40% control | 11.2 / 30 | 37.3% (22.4-55.1) | 10,832 | 967 |
| 1 | G1 mean logprob | 12 / 30 | 40.0% (24.6-57.7) | 11,735 | 978 |
| 1 | G2 logistic | 13 / 30 | 43.3% (27.4-60.8) | 12,161 | 935 |
| 1 | G\* length | 14 / 30 | 46.7% (30.2-63.9) | 12,584 | 899 |
| 1 | Deep 1.5B only | 16 / 30 | 53.3% (36.1-69.8) | 6,865 | 429 |
| 2 | Standard CoT | 15 / 30 | 50.0% (33.2-66.8) | 7,322 | 488 |
| 2 | Concise prompt | 13 / 30 | 43.3% (27.4-60.8) | 3,025 | 233 |
| 3 | Standard CoT | 76 / 100 | 76.0% (66.8-83.3) | 21,423 | 282 |
| 3 | Concise prompt | 61 / 100 | 61.0% (51.2-70.0) | 9,387 | 154 |
| 4 | Plain decoding | 11 / 15 | 73.3% (48.0-89.1) | 7.71 tok/s | - |
| 4 | Prompt lookup | 11 / 15 | 73.3% (48.0-89.1) | 3.12 tok/s | - |
| 4 | 0.5B draft | 11 / 15 | 73.3% (48.0-89.1) | 3.59 tok/s | - |
| 5 | 0.5B greedy | 21 / 50 | 42.0% (29.4-55.8) | - | - |
| 5 | 0.5B vote of 3 | 20 / 50 | 40.0% (27.6-53.8) | 1,990 s | - |
| 5 | 1.5B greedy | 31 / 50 | 62.0% (48.2-74.1) | 1,307 s | - |
| 6 | PAL run 1 | 67 / 100 | 67.0% (57.3-75.4) | 5,312 | 79 |
| 7 | PAL run 2 | 68 / 100 | 68.0% (58.3-76.3) | 5,541 | 81 |
| 7 | PAL + agreement + CoT fallback | 77 / 100 | 77.0% (67.8-84.2) | 19,513 | 253 |
| 8 | Free 550B alone | 91 / 100 | 91.0% (83.8-95.2) | 46,917 | 516 |
| 8 | 1.5B CoT | 76 / 100 | 76.0% (66.8-83.3) | 21,423 | 282 |
| 8 | Agreement router | 88 / 100 | 88.0% (80.2-93.0) | 18,854 + 10,853 | 338 |
| 9 | Free 550B alone | 84 / 99 | 84.8% (76.5-90.6) | 50,404 | 600 |
| 9 | 1.5B CoT | 70 / 99 | 70.7% (61.1-78.8) | 23,503 | 336 |
| 9 | PAL run 1 | 54 / 99 | 54.5% (44.8-64.0) | - | - |
| 9 | PAL run 2 | 54 / 99 | 54.5% (44.8-64.0) | - | - |
| 9 | Agreement router | 75 / 99 | 75.8% (66.5-83.1) | 20,515 + 9,715 | 403 |

Table 8. All measured arms. For the router, the two token figures are large-model tokens followed by local tokens.

## Appendix C: Prior runs not included

An earlier internal run in this project, on 22 November 2026, tested a routed combination of two free open models on 150 GSM8K test questions and reported 107 of 150 for the larger model alone, 75 of 150 for the smaller model alone, and 80 of 150 for the routed combination, with the routed arm using more tokens. Its per-question records were not retained and its sampling seed was not recorded in a form we can rebuild, so it is not used in any table, analysis or conclusion in this paper. It is mentioned only so the record of the project is complete.

The owner-supplied report of 22 November 2026 (gpt-5-mini baseline 26 of 64, wrapper 14 of 64, estimated 53% lower test-call cost) is the motivating document. Its companion reproducibility bundle was never available to us, no run in this paper reproduces it, and none of its numbers appear in our results.

## Appendix D: Exact prompts and scoring

These are the strings from the run scripts, unchanged. Questions are appended to the prompt with a leading newline where the script shows one.

**Standard chain-of-thought** (every local arm unless stated, and the large-model arm in Experiments 8 and 9):

    Solve step by step. End with 'Answer: <number>'.

**Concise** (Experiments 2 and 3):

    Solve briefly: write only the key calculations, no explanation. End with 'Answer: <number>'.

**PAL run 1** (Experiment 6, and the first PAL arm of Experiments 7, 8 and 9). The full prompt is the preamble, then the worked example, then the question, then the instruction:

    Here is an example of the format.
    Question: A shop sells pens at $3 each. Ana buys 4 pens and pays with a $20 bill. How much change does she get?
    ```python
    def solve():
        cost = 3 * 4
        return 20 - cost
    ```

    Now do this one.
    Question: <the GSM8K question>
    Write a short Python function solve() that computes the final numeric answer. Output only the code in one ```python block, no explanation.

**PAL run 2** (Experiment 7, and the second PAL arm of Experiments 8 and 9). Same structure, different example and instruction:

    Here is an example of the format.
    Question: Tom has 5 boxes with 12 apples each. He gives away 15 apples. How many apples are left?
    ```python
    def solve():
        total = 5 * 12
        return total - 15
    ```

    Now do this one.
    Question: <the GSM8K question>
    Reply with a Python function solve() returning the final number (use clear variable names). Only one ```python block, no explanation.

**Executing PAL output.** The first python code block is extracted; if there is no fence, the whole response is used. The string `print(solve())` is appended and the result runs in a subprocess with `sys.executable`, a 5-second timeout, and no network. A non-zero exit, a timeout, an exception, or a last stdout line that does not parse as a float counts as a failed answer, and a failed answer counts as wrong.

**Scoring.** The gold value is the text after `####` in the GSM8K answer field, with commas removed. The prediction is the last number after the last `Answer:` marker, matched with the pattern `-?[0-9]+(?:\.[0-9]+)?`; if there is no marker, it is the last number anywhere in the response. A prediction is correct only if it parses as a float within 1e-6 of the gold value.

**Sampling for Experiment 5.** The three 0.5B samples used temperature 0.7 with seeds 100, 101 and 102; the majority vote was taken over extracted answers, and ties went to the first sample.

**Large-model calls** (Experiments 8 and 9). The question plus the standard chain-of-thought prompt, `temperature=0`, `max_tokens=1200`, and completion tokens recorded from the response usage field. Requests retried with increasing waits on HTTP 429 and other errors, up to eight attempts.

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
