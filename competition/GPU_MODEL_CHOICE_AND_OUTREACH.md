# Model choice and company outreach

Checked December 6, 2026 Pacific. Qwen3.5-4B remains the recorded competition
model. The recommendation below changes our next candidate priority; no new
model training, track change or outreach message has occurred.

The [integrated project plan](GPU_PROJECT_PLAN.md) owns current selection gates
and budgets. It validates the documented Mini H200 path early, then selects one
primary family on Halo runtime and development evidence before final-test use.

## Why Qwen was selected

Qwen supplied a small, working engineering control: our Halo H100 run already
completed SFT, saving and evaluation. The five-step development comparison did
not improve seven-day pinball. It gives us no evidence that Qwen is the best
forecaster or that another model will perform worse.

For the user's goal of showing work to OpenAI and Thinking Machines, prioritize
GPT-OSS-20B as the next candidate and Inkling-2-Mini as a separate replication.
Keep Qwen as the control. Compare each model against its own starting checkpoint
on the same reviewed tasks before drawing cross-model conclusions.

The [experiment comparison](GPU_COMPANY_EXPERIMENTS.md) recommends the first
development screen and explains how its results select the next training run.

| Candidate | Role | Actual readiness |
|---|---|---|
| Qwen/Qwen3.5-4B | Existing control | Five-step Halo SFT engineering check completed. The current text-only recipe needs a serving/weight-sync bridge for online or environmental RL. |
| openai/gpt-oss-20b | Next OpenAI candidate | Shipped SFT is multi-node. A short-context single-H200 LoRA adaptation must prove load, SFT, save/reload and generation. The shipped Code Contests LoRA example is environmental GRPO with four trainer plus four server GPUs. |
| thinkingmachines/Inkling-2-Mini | Thinking Machines replication | Open weights; a one-H200 Halo SFT recipe exists. Mini adapter synchronization is explicitly refused in our pinned Halo version, so begin with SFT/offline work. |

The [OpenAI model documentation](https://developers.openai.com/api/docs/models/gpt-oss-20b)
identifies GPT-OSS-20B as a fine-tunable Apache-2.0 model with 21B total and 3.6B
active parameters. Active parameters do not determine total weight memory.
Halo's BF16 training and serving paths require their own resource measurements.

Thinking Machines' [Mini model card](https://thinkingmachines.ai/model-card/inkling-2-mini/)
lists 26.4B total parameters and 5.4B active with looping. Its quantized inference
footprint differs from Halo's roughly 52.8 GB BF16 model. The shipped SFT
workload peaked at 84.23 GiB on an H200. Do not promise an H100 fit from the
quantized inference size. See the pinned [Mini recipe](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)
and [GPT-OSS model contract](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/agent-docs/models/gpt-oss.md).

## Model and training platform are separate choices

Tinker can train Qwen as well as Thinking Machines and OpenAI models. A shared
Qwen experiment through Halo and Tinker can provide useful Thinking Machines
feedback. Match checkpoint revisions, rendering, loss masks, supervision,
optimization budgets and evaluation; the earlier Tinker/Halo work changed
serialization/objective details and is not a controlled backend comparison.

The current [Tinker catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
also offers a rate-limited free Mini training/sampling option. Prepaid accounts
need a positive balance. This account's positive balance and authenticated API
metadata access to Mini and GPT-OSS have been checked; generation is pending. Tinker-only
training does not replace the competition's Halo training requirement.

Tinker [retires its hosted GPT-OSS-20B option on December 14, 2026](https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/).
That service change leaves the downloaded OpenAI weights available for our own
Halo work. Use an exported, pinned artifact for the longer study. OpenAI's
[hosted fine-tuning platform is also winding down](https://developers.openai.com/api/docs/guides/supervised-fine-tuning),
so downloadable GPT-OSS weights are the appropriate OpenAI route for Halo;
hosted API models can supply separate evaluation baselines.

## Work worth showing

Prepare a short technical package containing the source-vintage audit, a
working evidence-check/revision demonstration, a documented benchmark and
measured within-model base-versus-trained results. Report unsupported claims,
false abstention, repair success and actual token/tool/GPU budgets. Include
failures and deterministic parsing baselines. Seek feedback on the design now;
share model-improvement claims after those measurements exist.

Our current concrete result is a provenance audit and implemented pipeline,
with 196 software tests passing. Historical price/evidence joins remain
unqualified. The source dataset size does not establish forecasting skill.
Keep the seven-day forecasting study and the grounding comparison separate.

## Published contact routes

First ask the Halo organizers for introductions to their OpenAI and Thinking
Machines model-track contacts. This is a proposed warm-introduction route.

| Company | Published channel | Purpose |
|---|---|---|
| Thinking Machines | tinker@thinkingmachines.ai | General Tinker inbox; ask to be routed to the appropriate technical contact |
| Thinking Machines | [Tinker Discord](https://discord.gg/KqqEZNX88c) | Community discussion and technical feedback |
| OpenAI | [Developer Discord](https://discord.com/invite/openai) and [Developer Forum](https://community.openai.com/) | Developer community feedback; an employee response is not guaranteed |
| OpenAI | [Researcher Access Program](https://openai.com/form/researcher-access-program/) | Formal research proposal and possible API credits |

Thinking Machines publishes the email and Discord on its [support page](https://tinker-docs.thinkingmachines.ai/support/).
OpenAI links its communities from the [official developer site](https://developers.openai.com/api/docs/models/gpt-oss-20b).
The research program offers up to $1,000 in API credits, reviews quarterly,
and states a four-to-six-week crediting period after an award decision. These
credits fund API use, rather than our Halo GPU bill. Eligibility and an award
have not been established.

## Draft for OpenAI

Subject: GPU evidence-grounding benchmark for GPT-OSS and Halo

I am participating in the Halo competition and building a GPU-market evidence
benchmark focused on supported citations, source timing and appropriate
abstention. We have implemented the source-vintage audit and are preparing
fixed-budget base-versus-SFT comparisons for GPT-OSS-20B. Current findings are
data-integrity and engineering results; model-quality comparisons are pending.
Could you route a short project overview to the appropriate open-models or
developer-relations contact? I would value feedback on the evaluation design
and relevant research programs.

## Draft for Thinking Machines

Subject: Inkling/Tinker evaluation of GPU evidence verification and revision

I am building a reproducible GPU evidence-verification task for the Halo
competition. We are planning an Inkling-2-Mini SFT comparison and a possible
Tinker replication using the same reviewed tasks and verifier. I would value
feedback on the benchmark and guidance on supported Mini adapter reload and
serving workflows. Could you connect me with the appropriate Tinker or Inkling
technical contact? I can share the source-audit summary and proposed evaluation
before the training comparisons are completed.
