# Post-training methods for GPU evidence and forecasting

The proposed methods fit a GPU evidence-verification and revision experiment.
Start with grounding SFT, assess an offline verified-reward stage, and attempt
multi-turn environmental RL after model-serving compatibility is established.
This is a design assessment; no new training or method comparison has run.

## What to adopt

| Reference | Application to this project | Timing |
|---|---|---|
| Tulu 3 | Separate SFT, preference and verified-reward checkpoints; curate domain data and evaluate each stage | Adopt the stage-by-stage discipline now; DPO is optional |
| DAPO | Later single-turn ablations around token normalization, clipping, sampling and length handling | Begin with an explicitly named offline GRPO baseline; full online DAPO requires additional mechanisms and a working rollout server |
| CodeGym | Learn to inspect source evidence, receive executable diagnostics and revise structured claims | Build a custom GPU evidence environment through Halo's environment API |
| ToolRL and Search-R1 | Tool-argument validity and retrieval-policy comparisons | Secondary studies after the source verifier and fixed-packet baseline work |
| SDPG | Teacher-assisted training when correct grounding completions are scarce | Later single-turn ablation with training-only gold hints and teacher compute reported |
| AReaL and Miles | Policy-lag and throughput studies | Defer until rollout throughput is a measured bottleneck |

[Tulu 3](https://arxiv.org/abs/2411.15124) provides the staged recipe reference.
[DAPO](https://arxiv.org/html/2503.14476v2) combines several algorithmic changes;
a loss option alone does not reproduce that recipe.
[CodeGym](https://proceedings.iclr.cc/paper_files/paper/2026/file/1e4322fddd833f83c855660ac65e428d-Paper-Conference.pdf)
uses synthetic executable environments. Transferring those ideas to GPU
evidence is our proposed adaptation and requires its own experiment.

## Compatibility in our checkout

The relevant methods are present at our pinned Halo base `b33183ca`; no upstream
merge is required. Their availability does not validate our exact checkpoint
and configuration. Our smoke recipe uses Qwen3.5-4B with
`text_only_model: true`. Online and environmental GRPO reject that flag because
the text-only and multimodal parameter names differ during weight sync.

Offline GRPO consumes pre-scored completions and avoids the serving bridge.
For online or environmental RL, first demonstrate compatible model construction,
save/reload, matching train/serve templates, generation, and first-weight-push
parity. Do not assume the existing SFT adapter can continue directly online.
Keep Qwen3.5 as the existing control. The updated
[model-choice assessment](GPU_MODEL_CHOICE_AND_OUTREACH.md) prioritizes GPT-OSS
as the next candidate for the same GPU evidence task. Reuse the Code Contests
infrastructure after its runtime gates pass; the domain benchmark needs its
own environment and labels.

The pinned [online contract](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/agent-docs/training-methods/grpo/online.md)
also separates single-turn rollouts from tool-using environmental training.
Offline `loss_type: dapo` supplies token normalization without importance ratios.
Equal-reward filtering alone does not implement replacement resampling. The
online clipping settings can be inert under a single update per generation.

SDPG extends online GRPO. Its training-only teacher receives a gold hint;
environmental GRPO uses a separate trainer. Forecasting labels still require
matured observations. See the [SDPG paper](https://arxiv.org/abs/2606.04036) and
[pinned implementation guide](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/agent-docs/training-methods/distillation/online-sdpg.md).

## First domain experiment

Test whether post-training improves supported GPU claim extraction and revision
under a fixed information and inference budget. A viral post about expensive
GPU clusters may establish a qualitative source claim while supplying no exact
GPU model, region, allocation or numeric rental rate. The model should preserve
the supported statement and decline the unsupported numeric fields.

Each task contains a frozen source packet and an as-of cutoff. The model drafts
an event record, can read permitted evidence and validate its draft, then makes
one final revision. Tools return bounded diagnostics such as span mismatch,
wrong contract, missing units or evidence observed after the cutoff. They never
reveal the correct gold answer or future price outcome. The final grader is
separate from the visible checker.

Proposed tool-enabled budget: at most three assistant turns, 512 generated
tokens per turn, 1,536 total generated tokens, a 4,096-token initial prompt,
two evidence reads and one draft validation. Bound tool observations too.
Register these proposed limits before an experiment. Use immutable local
snapshots during training and evaluation, with no live web in the reward loop.

First compare the starting checkpoint, grounding SFT, and a single-turn
SFT-plus-offline-GRPO branch. DPO is an alternative branch if reviewed
preferences encode errors beyond the SFT labels. Multi-turn SFT and
environmental GRPO are a later paired comparison after the serving gate.
Offline GRPO does not reproduce interactive environmental rollouts.

Evaluate each checkpoint under a single-submission budget and the same
tool-enabled budget. Compare models within each budget. Include an untuned
model with the identical tools, and a matched-budget revision control without
informative validator feedback. For a training-feedback ablation, branch from
the same SFT checkpoint and hold the final hidden reward fixed. Report first
and final correctness, wrong-to-right and right-to-wrong revisions, unsupported
claims, false abstention, token use, tool calls, latency and GPU time.
Use predeclared seeds and the same hyperparameter-search allowance. Include
candidate generation and teacher/rollout computation in the training budget;
report every measured comparison, including regressions.

## Dataset and reward gates

The current audit found zero qualified historical forecasting joins and only
three reviewed archive evidence records. The 1,886 X posts remain unlabeled
candidates. Those reviewed records support engineering examples;
paraphrasing them into many rows does not create independent evaluation data.

Grounding tasks can use permitted current snapshots without claiming those
snapshots were available historically. Licensed structured price facts and
owned controlled corruptions can bootstrap a smoke dataset. Natural source
claims still need independent semantic labels and a broader held-out evaluation.
Separate controlled tasks from real-source results and compare deterministic
parsing/rules as a baseline.

Split event, thread, source and syndication families before generating variants
or preferences. Review exact spans, source-claim status, scope, units, dates,
conflicts and answerability. Include answerable cases and justified abstentions.
Checkers establish structural constraints; a copied quote alone does not prove
that a claim follows from it or that the source is correct.

Use final task correctness as the first reward. Schema validity, verbosity,
tool success and calling the validator earn no reward by themselves. Incorrect
abstention on an answerable task fails. Include always-abstain and answer-all
controls, answerability-stratified results and risk/coverage reporting. Freeze
the evaluation set before model outputs; timeouts and invalid completions remain
failures in the registered primary score. Count discarded/resampled rollouts
in compute and token budgets.

Use engagement as a captured attribute and possible predictor. Assess its
predictive value against price outcomes. Preserve counter timestamps;
today's popularity cannot become historical engagement. Repeated snapshots
are required for growth rates.

## Connection to seven-day forecasting

Keep the existing U0/U1/T0/T1 forecast design and prospective registrations.
Freeze one extractor and materialize the same evidence inputs for U1 and T1;
compare extractor versions separately. Match T0/T1 realized-price supervision
and training budgets. Forecast rewards require matured observed prices.
Freeze any new checkpoint
before its forward cohort; do not update a policy on that cohort's outcomes.

Grounding gains can be a measured competition result if a suitable held-out
dataset and before/after comparison are completed. Seven-day forecasting gains
still require verified historical vintages or the longer prospective study.
The current 196 passing tests establish software behavior. Model quality still
requires the held-out comparison.
