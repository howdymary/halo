# GPU evidence grounding and seven-day forecasting

Updated December 7, 2026. The registered GPT-OSS grounding study is complete.
Its separate six-pass clean reproduction matched the original scores and interval.
The corrected fresh-cache training command also completed all 90 steps and
reproduced the original seed-17 adapter bytes. The three adapters, owned dataset,
static study and X announcement are public. Competition App access to the public
fork still awaits GitHub's account security check; final review remains unset.
The [machine-readable plan](gpu_research_plan.json) records the current state.

The project has two distinct questions. First, does Halo post-training improve
how a model reads GPU rental evidence and abstains when a fact is unsupported?
Second, do social inputs improve genuine seven-day price forecasts? The first
question now has a controlled result. The second requires future observations,
qualified inputs and a separately frozen forecasting experiment.

## Completed experiment and its limits

Halo LoRA SFT improved mean balanced grounded success from 77.92% to 95.83%
across three fixed optimizer seeds. The exact values are
0.7791666666666667 and 0.9583333333333334. The paired gain is
0.17916666666666667; its registered 40-family bootstrap interval is
[0.11456597222222223, 0.24376736111111086]. The interval conditions on these
three checkpoints and covers scenario-family variation. It excludes variation
across hypothetical training runs and natural news sources.

| Optimizer seed | Base successes / 480 | SFT successes / 480 | SFT balanced success |
|---|---:|---:|---:|
| 17 | 374 | 458 | 95.42% |
| 29 | 374 | 469 | 97.71% |
| 43 | 374 | 453 | 94.38% |

Percentages are displayed with rounding; exact counts and full-precision
comparison JSON accompany the report. Each matched pair ran in one H200 job.
All six passes returned all 480 requested presentations, with no missing,
truncated or runtime-error rows. Invalid schema still failed the scorer.

The main test contains 40 fictional fact-graph families and 160 questions.
Every question appears with low, high and absent likes. Those variants share
facts and gold; they are not independent samples. The primary comparison
averages cues within question, balances supported and unsupported questions
within family, and averages the three fixed checkpoint effects within family.
The bootstrap resamples those 40 families with 10,000 draws and seed 20261207.
The pretest practical criterion was a point gain of at least five percentage
points with an interval supporting improvement. Both numeric criteria passed.

The test shares question templates and three source grammars with training.
This establishes controlled scenario generalization. It does not establish
natural X/news reliability, price forecasting, or superiority to rules.

## Controls, transfer and costs of the improvement

| Frozen final control | Balanced grounded success | Interpretation |
|---|---:|---|
| Message-only rules | 100% | Explicit parser for the three controlled source grammars |
| Always abstain | 50% | Generic missing-field response citing all parsed records |
| First-record answer | 17.5% | Ignores the requested scope and returns the first parsed value |
| Fixed two-shot native base | 65.21% | Two preselected training demonstrations; no final-test prompt search |

The controls use the same supplied messages and frozen v3 scorer. Their public
code, prompt suffix and demonstration bytes reproduce the measured input and
deterministic-control hashes; the native two-shot outputs are retained. The two-shot pass returned all 480 responses without native
protocol truncation or runtime errors. It is a separate single pass, outside
the three-seed zero-shot headline. Prompt choice remains underexplored beyond this bounded comparison.

The separately sealed transfer set has 20 new fictional fact graphs, 20 new
narrative formats, 80 questions and 240 presentations. Canonical seed 17 was
selected before outcomes. Base success was 71.67% and SFT success 80.83%; the
paired 20-family interval for the difference is [-1.25, +19.17] percentage
points. It includes zero, so a positive transfer improvement is unestablished.
Both sides returned all 240 responses. Thirteen trained responses were not JSON
objects, compared with none on the base side. Format and fact-graph novelty
change together; this is still owned controlled data.

An additional unchanged-parser diagnostic was declared after interim primary17
inspection and before transfer model responses. It covered zero of the 240
new-format prompts. All three existing deterministic controls consequently
failed parsing. This measures that particular parser's grammar coverage; it
is not a universal abstention ceiling or the strongest possible parser.

The trained models generate about twice as many tokens and take about three
times the study evaluation wall time. Supplied-quote exactness declined on
seeds 17 and 43 and stayed unchanged on 29. Required proof coverage improved,
but the score does not measure relevance of every additional exact quotation.

| Seed | Base / SFT generated tokens | Base / SFT evaluation seconds | Base / SFT all-quotes-exact |
|---|---:|---:|---:|
| 17 | 23,092 / 49,952 | 575.025 / 1,721.508 | 100% / 99.375% |
| 29 | 23,092 / 50,058 | 502.281 / 1,444.214 | 100% / 100% |
| 43 | 23,092 / 49,947 | 540.658 / 1,646.783 | 100% / 99.375% |

Unsupported assertions fell from 50/480 on each base pass to 9/480, 10/480 and
12/480. False abstentions fell from 16/240 answerable presentations to zero.
The separate 24-task general diagnostic moved from 20 correct to 21, 22 and 23;
it cannot certify broad capability preservation.

A posthoc descriptive decomposition, without another statistical test, separates
schema/decision/value success from the additional citation/support requirement.
Base scores 414/480 on the former and 374/480 on full grounding. SFT scores
471/480, 470/480 and 468/480 before proof, and 458/480, 469/480 and 453/480 on full
grounding. These mixed flags do not isolate reasoning or a causal learning
mechanism. Every family effect, including regressions and zeros, is retained.

The high-minus-low unsupported-assertion difference is descriptive. It was
-0.625 percentage points on the base and -0.625, zero and zero after SFT.
Lower overall unsupported assertions do not establish reduced popularity
susceptibility. No causal effect of real engagement on prices is claimed.

## Dataset, training and validity decisions

| Split | Fact families | Questions | Cue presentations |
|---|---:|---:|---:|
| Train | 60 | 240 | 720 |
| Development | 20 | 80 | 240 |
| Final test | 40 | 160 | 480 |

Each family owns its sources, contract facts, four questions and all variants.
Two questions are supported and two unsupported. Meaning-changing contrasts
vary provider, GPU/VRAM, region, contract, unit or time eligibility. Likes-only
interventions change 10 likes, 100,000 likes or a missing count while preserving
substantive gold. No invented counters attach to real X IDs.

The main corpus is owned fictional prose and deterministic facts. It contains
no real X/news body or historical market-price label. Case/family splits are
fixed before rendering. Shared grammars are disclosed. Programmatic checks and
model-assisted semantic review covered the declared failure strata; review is
not represented as human annotation or independent real-world truth.

The selected recipe uses openai/gpt-oss-20b revision
6cee5e81ee83917806bbde320786a8fb61efebee, rank 16/alpha 32 attention LoRA, learning
rate 0.0001, one epoch, batch 1 and accumulation 8: 90 optimizer updates per seed.
Dataset seed 17 stays fixed; optimizer/data-loader seeds are 17, 29 and 43. Native
BF16 loading, eager attention, live frozen sinks, no packing and Harmony final
prefill are matched across base and trained evaluation. Full training rows fit
4096 tokens; inference allows 4096 prompt plus 2048 generated tokens, greedy
sampling and 120 seconds per request. Failures are retained; no JSON repair or
source/gold truncation is used.

Development selected recipe A: 69.17% to 99.58% grounding, with the small generic
check 20/24 to 21/24. Candidate B was not run. The active policy is evaluation-v3;
earlier v2 strict-metadata diagnostics are retained separately. Recipe, model,
data, renderer, scorer, seeds, source hashes and costs were frozen before final
responses. The original frozen-registration SHA256 is
bec2dfca01c3b9119c6324e65240ec5b15393255523fcbcd4304ff8a03419838.
No test-based retuning, best-seed selection or favorable retry was used.

## Why these choices

| Decision | Reason and consequence |
|---|---|
| Keep evidence reading separate from forecasting | Source support is gradable now; future price skill needs qualified outcomes that have not matured |
| Use GPT-OSS for the primary entry | Its Halo train/save/reload path and native development headroom worked within the measured budget; this is not a general company/model ranking |
| Use SFT before preference optimization or RL | Ordinary SFT produced a measurable learning result; more rollout machinery does not repair weak data vintages or establish forecast truth |
| Keep a strong rules control | The grammar is structured enough for rules; an LLM is not required for this controlled deployment case |
| Retain a separate format test | Family-disjoint facts alone do not establish new-format robustness; the observed transfer result remains inconclusive |
| Keep canonical seed 17 | Its selection preceded results; publishing only the best seed would distort the result |
| Preserve actual tokens and time | Equal ceilings do not imply equal realized compute, and unmerged adapter serving is slower here |
| Prefer prospective forecasting | Historical input timestamps cannot exclude later information in pretrained weights |
| Preserve broad X samples alongside popular posts | Popular-only sampling can hide ordinary or contradictory evidence; attention is a candidate feature, not impact proof |
| Freeze one reader across social forecast arms | A better reader only in the trained-social arm would mix input quality with forecast-training effects |

Both GPT-OSS and Inkling-2-Mini completed native Halo two-step artifact gates.
Mini's compact 512-token check exhausted its allowance on two training-case cues
without final JSON. A separate 2048-token adapter-only reload completed both
correctly with a 450-second request allowance. They used 1321/1212 generated
tokens, including 1224/1115 reasoning tokens despite the native none hint.
This checks one already-trained fact graph and two cues. It adds no base pair,
new training, held-out quality claim or effect on primary selection. A full native
Mini ranking has not been run. The 96-completion Tinker screen is separately
hosted development evidence, funded by Iterate. Its GPT-OSS
endpoint retires December 14 and is not a long-study dependency. Prior Qwen
smoke engineering did not improve its one development forecast comparison.

## Real data and historical-vintage audit

The separate offline reader-to-signal bridge transports price claims into
review-pending records, with typed abstentions and rejections. It preserves the
raw prompt/prediction, model and adapter hashes, collector records, exact quote
offsets, units, contract identity and declared source clocks. Every declared reader-visible
source must pass integrity and cutoff checks, including uncited sources. Literal
quote presence does not establish that the quote supports a model's price claim.
Unknown rights and semantic support still require independent review.

This new engineering component performs no inference, event classification,
qualification or forecast issuance. It is separate from the frozen experiment
and locked price-only workers. It does not turn the trained reader into a social
forecaster. Its 19 targeted tests and Ruff passed in the pinned official image,
without GPU or external-source calls. Its interface and limitations are documented in
[GPU_READER_SIGNAL_BRIDGE.md](GPU_READER_SIGNAL_BRIDGE.md).

The retained audit contains 489,641 price candidates and 2,266 evidence candidates.
Three archived evidence bodies passed the evidence audit, but strict historical
price/evidence forecast joins remain zero. Counts are not usable training
labels. Source versions, units, contract identity, freshness and reuse scope
remain separate gates. See the [coverage report](GPU_SOCIAL_COVERAGE_REPORT.md).

A bounded follow-up bound two October 1/8 S3 objects to historical server-upload
times and exact bytes. It found 1,416 matched offer identities and 331 recorded
price changes, but only one calendar-origin candidate. A collector-version
change and unverified historical public-access timing remain confounds.
GitHub Actions metadata supplied code provenance without price-byte provenance, and the reviewed
HF uploader retained no independent commit/LFS receipt. These remain unqualified exploratory leads for historical forecasts.

The retained X feed has 1,886 distinct IDs. Its 175 exploratory high-engagement
posts include 142 with rental/capacity text matches. Counters are capture-time
snapshots. The separate December 7 batch returned 60 records/54 distinct IDs;
these totals are not summed without deduplication. Two broad and two filtered
queries remain separate. Missing edits and historical counters remain unknown.
GDELT metadata supports discovery; article bodies and reuse rights need separate checks.

Direct provider intake retained 357 candidates: 312 Lium, 42 Azure and 3 AWS. Of these,
277 pass initial native-quote filters and none qualifies the original strict
panel. Lium's quoted USD/GPU-hour is not divided by its minimum rental allocation.
The reviewed Azure eight-A100-80GB SKU is ND96amsr_A100_v4. Source retrieval does
not by itself establish training or public-history redistribution rights.

## Prospective operation and longer forecasting design

The original eight-contract AWS/Azure index pilot stays unchanged: 55 daily
origins December 8–January 31, with analysis after February 9 UTC. Its source
snapshot is currently stale and has zero fresh qualified rows. Its original
00:10 settlement, 17:30 collection and 19:10 issuance routes are preserved.

A separate bounded provider-history worker is deployed on the shared 17:10 UTC
tick, from December 8, with no retry/backfill and an $8 reserve. Its source lock
is 384ad7597cc385140861f85f521bf0fe9a7864528789f1a3da6e31fb6446c524.
A separate fixed-offer monitor follows six secure US Lium A100/H100-80GB IDs
and one Azure meter control. Its lock is
ac1c29ce787a8aacee3638c61d25e644c62dc276845e1db6b1475aad45d7a9b5.
It issues persistence at 19:30 UTC, using 17:00–19:00 quotes, and settles after the
seven-day target day ends at 00:30. The first possible settlement is December 16,
after the competition deadline. It has zero issued forecasts or matured labels.

The target is a literal provider-reported advertised field. Tax, OS and tenancy
terms remain unknown; it is not an executable all-in contract or transaction.
Lium GPU-hour and Azure VM-meter-hour remain separate. Missing or changed-identity
offers remain missing; there is no replacement, forward fill or zero-price truth.
The numerical arm is explicitly unfit and falls back to persistence. No raw-source
LM training, public history redistribution or old-panel qualification is enabled.
Durable receipts and independently timestamped server-log exports support
vintage audits. An optional signed-timestamp prototype passed offline checks, but the free
service rejected its live request during serial-number generation. No signed
token or companion deployment resulted. Existing server-log provenance remains;
it does not establish source truth or a public cryptographic timestamp.

The longer forecasting question uses these separately frozen arms:

| | Price history | Same history plus X/news |
|---|---|---|
| Untuned base | U0 | U1 |
| Halo forecast SFT | T0 | T1 |

Social arms receive identical packets from one frozen reader. T0/T1 share the
same realized-price supervision, optimizer budget and validation search; neither
gets an extra grounding loss. A base/trained-reader comparison is a separate
fixed-forecaster experiment. Grounding SFT is not forecast SFT.

Primary future loss is paired seven-day q10/q50/q90 pinball in USD/GPU-hour,
with persistence and numerical price-only references. Invalid forecasts get
the same frozen history-only fallback; missing truth stays missing. Report
interval coverage/width, changed/unchanged prices, providers, failures and cost.
Inference uses calendar-aware blocks respecting overlapping horizons, not
independent contracts, quantiles or daily rows.

The draft 26-week calendar runs February 7–August 1, 2027, with analysis after August 10.
Registration needs eight contracts across three providers, 56 eligible history
days, observed variation, cleared data, actual frozen artifacts and a development
precision/power assessment. The current native monitor does not meet those
requirements. Missing readiness requires registration of a later future calendar.
Labels must settle before training; chronological splits purge at least seven
days and quarantine cross-boundary source/event duplicates. Pre-origin weight
freezes matter even when historical inputs have timestamps.

## Budget, reproduction and release

The envelope remains $200 Modal plus $5 Tinker. Existing account credits exceed
this experiment's envelope; that does not enlarge it. A conservative completed-run
reconciliation retains $68.35 for development, primary/auxiliary compute, the
six-pass reproduction, cold training check and miscellaneous CPU/storage/network
allowance. Mini reserves another $3; provider history, native monitoring and the
shared clock reserve $16. Known selected retained caches/artifacts total 44.724 GiB;
nine-month storage at $0.15/GiB-month reserves about $60.38. A separate 32 GiB
planning hold for the combined failed and corrected cold outputs reserves
$43.20. Their completed no-follow inventory measured 25.762 GiB of regular
files across both outputs and sibling receipts/logs, within that combined hold;
all failed-run files remain intact. The failed optional timestamp prototype holds $1 and has no future
service commitment. Together these modeled holds total $191.93 of $200.

These are conservative planning amounts, not invoices, an account-wide storage
audit or freshly verified balances. The storage inventory excludes unlisted old
models. Completed GPU windows replace earlier unused holds while retaining the
original miscellaneous allowance. If the cold cache exceeds its planning hold,
all artifacts stay intact and the budget is reviewed before further discretionary
work. No cache deletion or purchase is authorized by this plan.

Firecrawl keeps its 6,000-credit gross ceiling, including 175 initially debited
and a 5,825-credit prospective ledger with 40/day. The latest reviewed prospective
ledger records 28 gross credits and 5,797 remaining. Two documentation-read
charges were reconciled afterward with their actual operation IDs; that record
is accounting, not a pre-call reservation. Refunds never expand limits;
unknown charges remain held. Existing credits have dated expiry evidence beyond
the study horizon, and the daily intake checks the actual balance before calls.

The portable training command rebuilds exact data, audits masks and resolves
candidate A with pinned revision and relocated output paths. Its official-image
CPU preparation passed. The initial cold command downloaded its public base
weights, then failed before optimizer updates when a long scratch TMPDIR
exceeded the Unix-socket path limit. The 12.8566 GiB output remains intact. A
short-local-IPC fix passed actual Manager/map2, 720-mask and fault-guard checks
in the official image. One corrected fresh GPU run then completed all 720 rows
and 90 optimizer steps, with weights and configuration byte-identical to the
original seed-17 adapter. Its host command took 345.850 seconds; this is a
training-portability check, with no new held-out evaluation or primary replicate.
Both cold outputs remain retained. The exact six-pass
model evaluation completed from a fresh clean source clone with all three
adapters, all 480 rows/pass and the frozen native path. All per-seed scores,
the aggregate and its family interval matched the original result. This replay
used a warm public-base cache and local adapters: 7635.815 seconds for evaluation,
7658.619 seconds for the host command, about 127.64 minutes. It adds no independent
primary replicates. All 51 declared model, dataset and Space files passed
anonymous download and hash checks at their recorded immutable revisions.
The live report and both figures render. These checks establish file transport;
full anonymous cold inference remains unperformed, and hosted dataset-viewer
processing is partial. The complete replay takes longer than 30 minutes;
the current official manifest exempts model retraining and evaluation from
that budget. Its generic brief-rerun language is not a measured timing claim.
See [training instructions](GPU_EVIDENCE_TRAINING.md).

Final integrated validation passed all 347 project tests and Ruff in the pinned
official image, including the UUID delivery fix and portable controls. The unmodified upstream convention suite recorded 763 passes,
three failures and four skips: a CPU BF16 routing-gradient tolerance, Gloo stall
timing and gVisor's missing clear_refs interface. It is not reported green.
The figure-only export image adds Matplotlib 3.10.7 to the exact official base;
training, evaluation and the frozen statistical analysis used the original image.

The public release includes all three adapters, owned training/eval
data and generator, controls, source/scorer/renderer hashes, raw predictions,
negative results, model/data cards, figures, cost/provenance report and a static
HF Space writeup. Modal and Firecrawl are substantive partner entries. Tinker
is separately identified; Baseten/White Circle credit activation alone is not
claimed as substantive use. The [public study](https://huggingface.co/spaces/mliuuu/gpu-evidence-study)
links the models, dataset and [source branch](https://github.com/howdymary/halo/tree/work).
The [announcement](https://x.com/howdymary/status/2130191717928419729) is published.
The participant authorized the release and final review. The public fork's App
access still awaits GitHub's security check, so final_review remains false.
The [public verification record](artifacts/gpu-evidence-public-release/README.md)
contains the file hashes and verification scope. The confirmed cutoff is
December 13, 2026 at 23:59 Pacific.

## What follows from the results

Complete the App security check and final submission metadata.
The next research priority is qualified real data and a genuinely new natural
or format-held-out evaluation. Current transfer items have been inspected and
must not become a fresh selection test. More varied training prose, structured
output control or an evidence-repair ablation would need separate registration
and untouched evaluation data. Another model or RL stage alone cannot supply
missing price vintages, independent market shocks or source permissions.

Continue bounded price/X/news intake and retain every missing interval. Check
variation and price-only references before training a forecast model. A positive
controlled reader result can motivate that work; only matured prospective
forecasts can establish its value for GPU prices.
