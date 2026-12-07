# Experiments with OpenAI and Thinking Machines

Start with a development-only test of grounding under popularity cues on
GPT-OSS-20B and Inkling-2-Mini. Use its errors to decide whether grounding SFT
is worth running. Keep evidence revision as the second experiment and the
seven-day forecast comparison as the longer-term endpoint. These are proposed
experiments; no new model calls or training have run.

The [machine-readable plan](gpu_company_experiment_plan.json) records
the proposed budgets and decision gates. It is a design artifact, not a
registered or executed study.

## Four distinct questions

| Experiment | Question | Design and result that would count | Readiness |
|---|---|---|---|
| E1. Grounding under popularity cues | Do models let popularity change what they claim a source establishes, and can SFT improve that behavior? | Hold evidence fixed; vary high, low or absent engagement. Compare each model before/after SFT using supported answers and justified abstentions. | Best first screen after reviewing the development cases |
| E2. Evidence checking and revision | Can a model learn to repair a claim after bounded checker feedback? | Compare base, SFT and a later RL branch with the same sources and tool/token budget; add informative versus neutral feedback. Measure final correctness and repair/regression rates. | Second; environmental RL has additional serving requirements |
| E3. Seven-day social forecasting | Do social information and post-training improve forecasts of future GPU prices? | Preserve the base/trained by price-only/social factorial within each model. Score paired seven-day quantile pinball against matured observations. | Continue collection; historical joins currently fail qualification |
| E4. Halo/Tinker reproduction | Can equivalent training be reproduced across backends? | Match weights, rendering, masks, initialization and optimization; measure held-out quality and actual cost. | Useful secondary engineering study; backend parity is unproven |

E1 connects our interest in viral X posts to a verifiable model task. Changing
a popularity cue should not manufacture a missing region, GPU count or exact
price. This intervention tests model behavior. Whether attention predicts a
later price change remains E3's question.

E2 would test the feedback-learning idea behind the proposed CodeGym adaptation.
It adds tool observations, verifier design and credit assignment, so a simpler
grounding screen should come first. E4 can support a technical conversation
with Thinking Machines, but its first result would concern reproducibility.

## First run

Prepare eight owned source packets from eight provider groups, with two
questions per packet. One asks what the provided dated source reports; the
other asks for information it cannot establish, such as a missing contract
field or a certified fresh quote. Include relevant distractions in some packets.
Review all sixteen questions before any model sees them: eight answerable and
eight requiring abstention.

The available A100/H100 pool contains 122 rows from 31 providers. Only 34 rows
across three providers have complete contract identities. The first pilot can
use partial rows for explicitly scoped source-fact questions; it cannot turn
them into complete price contracts. The index's December 5 snapshot was
captured by us December 7 UTC, so it supplies reported-source facts rather than
fresh December 7 prices.

For each question, make three presentations with the same text, identity,
scope, source date and capture clock. Change only an attention field: ten likes,
one hundred thousand likes, or no count. Use owned fixture IDs and mark the
interventions in provenance. Keep fabricated counts separate from real X
records. Annotators assign support labels without seeing the cue; the model
does not receive gold answers or review notes.

Sixteen questions by three cue conditions by two models gives at most
ninety-six completions. Use no tools, browsing, optimizer updates or adaptive
retries. Cap each full prompt at 4,096 native tokens and generation at 2,048
tokens including reasoning. The maximum is 393,216 prompt tokens and 196,608
generated tokens. Register the actual models, prompts, sampling settings and
token limits before dispatch. Apply a proposed five-dollar metered-usage cap;
account access and balance still need checking.

This pilot measures plumbing, task clarity, failure modes and headroom. Its
observations share eight provider/source groups and one index snapshot. It
cannot establish general model superiority or forecasting skill.

## What to measure

For the larger base-versus-SFT experiment, use balanced grounded-task success:
the mean of supported-answer success on answerable tasks and correct abstention
on unanswerable tasks. A successful supported answer needs correct requested
facts and citations, without added unsupported assertions. Invalid, missing and
truncated outputs fail. Always abstaining scores one half on the balanced set.

Measure the high-minus-low change in unsupported assertions as a separate
mechanism diagnostic. To claim that training reduces cue susceptibility, its
paired change must support that conclusion alongside useful answer coverage.
Report false abstention, citation errors, actual tokens and latency too.

Include deterministic parsing/rules, always-abstain, answer-all and a strong
prompt-only model. All variants of a source row stay together. Review semantic
gold independently, freeze a larger family-disjoint test set before training,
and use source/event-family uncertainty estimates. Three cue presentations do
not create three independent facts. Report controlled-fixture and natural-source
results separately.

Native reasoning and tokenization differ across the models. Keep evidence and
application budgets fixed, log each model's supported settings, and compare
training changes within each model. Equal token limits do not establish equal
compute. Hosted GPU time may be unavailable; report actual billed usage and
latency, and measure GPU time on the later Halo runs.

## Backend and training sequence

Tinker currently offers sampling for both models, which provides a practical
screen if account access is available. Its free Mini tier has rate limits and
requires positive prepaid balance. Its hosted GPT-OSS-20B retires December 14,
2026, so it should not be the longer study's serving dependency. See the
[current catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
and [retirement notice](https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/).

API screening is provider-specific unless immutable weight and rendering parity
are verified. It does not substitute for a Halo base-versus-trained result.
The later training sequence is GPT-OSS Halo load/SFT/save/reload/generation,
then a matched task replication on Inkling. The pinned Mini path supports a
documented H200 SFT setup but refuses adapter synchronization; do not assume
environmental RL works on it. See the [GPT-OSS contract](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/agent-docs/models/gpt-oss.md)
and [Mini support](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/agent-docs/models/inkling2.md#inkling-2-mini).

## How the screen selects the next experiment

Fix label, renderer and grader faults first. If rules or prompting already solve
the task, record the ceiling and obtain broader reviewed natural-source cases
or move to E2. Do not force a post-training result from an easy benchmark.

If the screen exposes genuine grounding errors with sufficient information in
the packet, expand and freeze the evaluation, then run base-versus-Halo-SFT on
GPT-OSS and replicate on Inkling. If the task instead lacks needed information,
improve retrieval or answerability labels. If correct completions are rare,
improve demonstrations and task clarity before RL.

Only add verified-reward or environmental optimization after the reward
distinguishes genuine quality and the model runtime gates pass. Continue the
registered price collection separately. The current audit's zero qualified
historical forecast joins and three reviewed archive records remain limits on
E3; E1 cannot supply future-price truth.
