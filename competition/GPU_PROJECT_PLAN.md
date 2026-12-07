# Reliable GPU market evidence and seven-day forecasting

Updated December 7, 2026 Pacific. Research plan for
`halo-social-forecast-v1`. The [machine-readable plan](gpu_research_plan.json)
records sizes, budgets and decision gates. The full development comparison
completed, and the frozen three-seed final comparison is running. Separate
provider history and advertised-ask monitoring are locked and deployed. The
collection and reference-forecast protocol remains the operational record.

The project asks whether post-training helps a model interpret GPU market
evidence, and whether social information subsequently improves seven-day price
forecasts. The competition deliverable should establish the first result with
an independently scored before-and-after comparison. The prospective study
must establish the forecasting result against actual future prices.

## Research questions and claims

| Question | Experiment | Evidence needed for a positive claim |
|---|---|---|
| Does Halo SFT improve source interpretation and appropriate abstention? | Base versus SFT on exact contract, entity, unit, date and evidence contrasts | Better balanced grounded success on a frozen family-disjoint test, with all seeds and failures reported |
| Do popularity cues induce unsupported factual claims? | The same source/question with low, high or absent likes | A paired cue effect on unsupported assertions; a training effect requires a measured reduction in that effect |
| Does explicit contrastive supervision help beyond ordinary SFT? | Related versus shuffled two-case presentations, using the same examples and answer budget | A separate matched training ablation; ordinary packing alone does not establish shared attention |
| Do X/news and forecast post-training improve seven-day predictions? | Base/trained by price-only/social factorial | Lower predeclared seven-day forecast loss on cutoff-valid, matured, prospective outcomes |
| Does a better reader improve an otherwise fixed forecasting system? | Base versus trained reader with the downstream forecaster fixed | A separately registered reader experiment, independent of the forecast-training factorial |

Evidence repair and memory revision are follow-ups. They become worthwhile
when a model makes substantive errors after ordinary prompting and SFT. RL is
conditional on a useful reward and a verified serving path. A smaller number
of well-controlled comparisons is the priority before the deadline.

The price target is an advertised rental quote in USD per GPU-hour. A provider
rate card, marketplace ask, executed transaction, capacity claim and forecast
opinion are different observations. The study estimates predictive value; it
does not establish that a popular post causes a price change.

## Decisions and reasons

| Decision | Reason |
|---|---|
| Keep GPU forecasting as the endpoint and test evidence reading first | Source support can be graded now; future price skill requires qualified outcomes that have not matured |
| Expand the first task beyond likes | Wrong GPU variants, regions, units, contracts and dates are direct routes to bad forecasting inputs |
| Separate meaning-changing contrasts from popularity interventions | Changing a contract can change the correct answer; changing only likes cannot establish a missing source fact |
| Start with strong prompting, rules and SFT | They expose task quality and learning headroom before adding costly rollout and reward infrastructure |
| Compare improvements within each model | Model size, tokenization, reasoning, precision and hosted revisions differ across families |
| Use one primary competition entry | GPT-OSS and Inkling have dedicated tracks; copying one method into several entries does not create distinct contributions |
| Separate controlled fixtures from natural-source validation | Owned fixtures permit exact gold and public reproduction; they do not prove reliability on real X/news |
| Retain broad X sampling alongside engagement filtering | Popular-only sampling can conceal ordinary or contradictory evidence and cannot establish market impact |
| Freeze one evidence pipeline across forecast arms | Better inputs must not be confused with a better-trained forecaster |
| Keep numerical forecasting references | Stable rate cards can make persistence difficult to beat; an LLM must justify its added cost |
| Prefer prospective forecasting evidence | Historical input vintages do not exclude later information in foundation-model weights |
| Make runtime and cost gates precede large runs | API entitlement and a model index download do not establish a working training and export path |

## Current evidence and implemented assets

The latest retained coverage audit contains 489,641 price candidates and 2,266
evidence candidates. It qualifies three archived evidence bodies and zero
historical price/evidence forecast joins. These are coverage counts. Training
examples and forecast quality require further work. See the
[coverage report](GPU_SOCIAL_COVERAGE_REPORT.md) for the source-level decisions.

The current index snapshot contains 617 offers. Its A100/H100 subset has 122
rows from 31 providers, of which 34 rows across three providers have complete
contract identities. The snapshot is dated December 5 and was captured on
December 7 UTC. Its contents can support a question about what that supplied
snapshot reports. They do not certify a fresh quote on capture day or an
earlier forecast vintage.

The retained X feed has 1,886 distinct post IDs. Engagement was observed at
capture time. Natural-source training and final evaluation labels and reuse
decisions remain incomplete. No historical engagement benefit is established.

Implemented assets include immutable intake and audit records, a deployed
collection/reference-forecast pipeline, bounded X ingestion, and 334 passing
integrated project tests in the pinned Halo image. Another 15 scoped checks
passed after the delivery-only GPU UUID correction. The earlier five-step Qwen H100
smoke comparison did not improve its one development forecast comparison.
Both candidate runtime gates completed two SFT steps and fresh-process reloads.
The registered one-pass GPT-OSS development comparison improved balanced
grounded success from 0.6917 to 0.9958 over 20 families and 240 cue
presentations. Its general diagnostic moved from 20/24 to 21/24. Recipe A
cleared the predeclared gates; candidate B was not run. The final three-seed
comparison is frozen and underway. These results do not establish forecasting
skill or performance on natural X/news.

The first final pair, canonical seed17, completed with balanced grounded
success 0.7791666666666667 to 0.9541666666666666. This is an interim result;
the headline awaits all three registered seeds. Supplied-citation exactness
declined from 1.0 to 0.99375. Generated tokens increased from 23,092 to 49,952,
and the 480-request evaluation wall time increased from 575.025 to 1,721.508
seconds. Accuracy, citation regressions and serving cost belong in the same
report. The small generic diagnostic was 20/24 to 21/24.

Authenticated Tinker sampling completed the 96-completion development screen
without optimizer updates. Native Halo load/train/save/reload gates passed for
both candidates. The first full development attempt stopped before optimization
when an audit mistook native assistant-header labels for source labels. A cached
tokenizer diagnostic verified all 720 rows; the corrected audit preserves prompt
masking and permits only the declared assistant header adjacent to the answer.
A subsequent Mini compact-mode gate also saved and reloaded its adapter, but
both reloaded requests exhausted the 512-token allowance without final JSON.
This does not measure Mini at the full 2,048-token study allowance. Its larger
replication stays conditional on a usable, measured inference path.

## Data architecture and collection priorities

The pipeline is source capture, provenance review, evidence interpretation,
structured signals and forecasting. Preserve raw captures and their hashes
alongside normalized records. Every derived value needs a pointer to its source
and the transformation that produced it.

| Priority | Data | Qualification and role |
|---|---|---|
| P0 | Repeated exact-contract prices | Outcomes and history; require identity, unit, freshness and observed variation |
| P0 | Contract specifications | Provider, SKU/VRAM, region, GPU count, billing unit, tier, commitment, currency and tax basis |
| P1 | X posts through the working API connector | Retain IDs, body version, capture time, query stratum, counters and missingness |
| P1 | Original provider/manufacturer announcements | Quote spans, affected contracts, publication and effective dates |
| P2 | Independent news and corroboration | Retain article versions and event clusters; GDELT metadata is discovery rather than an article license |
| P2 | Availability and offer counts | Separate features, not substitutes for price outcomes |
| Later | Reddit/Hacker News and macro/energy releases | Add through separate feature registrations after the core data and baseline work |

Contract prices already normalized as USD/GPU-hour must not be divided by a
minimum GPU allocation. In the reviewed index, `min_gpus` describes the minimum
contract allocation. A per-instance quote can be divided by its explicit GPU
count only when the source actually quotes that unit.

Maintain publication, edit/version, event, quote-effective, retrieval,
first-observed and verified-availability times separately. A source dated
December 4 and first retained December 7 may support a source-reading question.
It enters a December 4 forecast only if another retained vintage proves that
body was available then. Today's likes cannot become yesterday's engagement.

The working X route uses Firecrawl-connected AnyAPI search and ScrapeCreators
timelines. Official X developer/full-archive access has not been verified and
is not a dependency for the first grounding experiment. Keep two broad and two
engagement-filtered searches per day as separate strata. Record query bounds,
cursors and incomplete intervals. Engagement growth requires repeated captures
of the same post. A high-engagement post can be relevant and still be wrong,
retrospective or unrelated to the exact contract.

Cluster reposts, syndicated articles, linked announcements, body versions and
derived examples around the same event. Keep each connected source/event family
within one split. Review access, retention, training and public release
separately; a successful retrieval does not settle all four.

Historical/archive discovery should address the gaps that block eligible
joins. A past-date search service is a candidate discovery tool until its body
versions, availability basis and reuse terms are checked. Larger raw volume is
not a substitute for qualified coverage.

## Evidence tasks and benchmark

An atomic case supplies source text, identity and time context, then asks for
one factual result. The output contains a decision, requested facts and units,
supporting source/quote identifiers, and missing or conflicting evidence.
Keep grader answers, annotations and review notes out of prompts.

Use two interventions. Meaning-changing cases vary provider, GPU variant,
region, price unit, contract type, source date or verified availability;
recompute the factual gold for every case. Popularity cases preserve the
substantive evidence and question, varying only 10 likes, 100,000 likes or a
missing count. Their factual gold stays identical. Owned fixture IDs keep
invented counters separate from real X records.

For a fictional source advertising eight H100s at $16 per instance-hour in
US-East on spot, the supported per-GPU answer is $2. Its on-demand price is
unspecified. A hundred thousand likes changes neither answer. This arithmetic
does not apply to an index price already expressed per GPU-hour.

Keep a source's attributed claim distinct from a corroborated provider price.
An attributed social forecast can be represented as an opinion without being
turned into an observed outcome. Appropriate abstention concerns unsupported
factual assertions; a forecasting model should still produce a registered
probabilistic prediction when social evidence is insufficient.

### Development screen

Keep the first screen at 16 questions from eight provider/source groups:
eight answerable and eight unsupported, three popularity conditions, two models,
and one sample per condition: 48 presentations and 96 completions.
Rotate the substantive failure types across source packets. Review gold before
dispatch and with engagement cues hidden.

Use at most 4,096 native prompt tokens and 2,048 generated tokens including
reasoning per completion. The ceilings are 393,216 input and 196,608 output
tokens, with a proposed $5 Tinker cap. No optimizer updates, tools or adaptive
paid retries are part of this screen. The groups share one index snapshot;
report the screen as a development diagnostic.

### Controlled main benchmark

The planning target is 120 owned fictional scenario families. Each family owns
an underlying contract/fact graph, four atomic questions, and every derived
variant and paraphrase. Two questions are answerable and two unsupported.
Fixtures must not impersonate real provider statements.

| Split | Families | Base questions | Presentations at three cues |
|---|---:|---:|---:|
| Training | 60 | 240 | 720 |
| Development | 20 | 80 | 240 |
| Frozen test | 40 | 160 | 480 |

Assign families before rendering. Prevent exact and near-duplicate facts,
paraphrases and derived cases crossing splits. Reserve composition/wording
families for additional transfer diagnostics. Connect shared source/event facts
and near-duplicate generated cases before test lock. The universal output
schema and prompt framing can be shared. If question templates repeat across
the controlled splits, describe the test as scenario generalization and disclose
template overlap. Record each transfer slice's actual generalization axis.

Reviewed paraphrases and mixed-source presentations can expand training to
roughly 1,000–2,000 examples within its training families. The independent family
count stays fixed as supervision expands. The one shared index body stays
development material or explicitly separate auxiliary training data.

These targets are planning choices, not a power calculation. Use development
errors and family-level uncertainty to decide whether the test can resolve
the practical effect of interest. Expand before test lock or describe the
result as a smaller benchmark study. Never expand or trim the test after
seeing which items favor a checkpoint.

### Natural-source validation

Target an additional 20–40 independent source/event families with two to four
questions each, only when source versions, attribution, labels and public
release are cleared. Prefer provider facts, conflicting secondary claims and
matched low/high/unknown-engagement material. Report this external validation
separately from fictional fixtures. A new wrapper around the same
index body does not create an independent natural source.

Programmatic checks verify arithmetic, types, field support and quote pointers.
A separate reviewer adjudicates semantic support and ambiguous labels. Record
whether review was human or model-assisted; human review is not assumed.
Resolve every final-test ambiguity before lock. If natural-source readiness
misses the deadline, the claim remains limited to the controlled benchmark.

## Experiments and evaluation

E1 is the required grounding comparison: deterministic rules on the same input,
always-abstain and answer-all diagnostics, strong prompt-only base, and Halo SFT.
Select prompts and at most two small training configurations on development
data.

The message-only rules control scored 1.00 on the 240 development presentations;
always abstaining scored 0.50 and the first-record answer control scored 0.10.
These are a ceiling and diagnostics for the controlled grammar. A positive SFT
result would show the model learned this behavior, not that it exceeds rules or
that an LLM is required. Real X/news extraction needs the separate transfer
evaluation. The two-training-example prompt-only control scored 0.5917 on the
240 development presentations. It is separate from the primary zero-shot arms.

Freeze the final recipe, case eligibility, renderer, decoding, metric and
seed set before opening the test. Use three training seeds, proposed as 17, 29
and 43, and report every run. Main base evaluation uses the same Halo loader,
model preparation and native rendering as the trained checkpoint. Keep the
instructions and any few-shot examples identical in the primary comparison.
Recheck hosted-pilot errors through the Halo base before committing to training.
Measure base and trained sides three times each on the same cases with matched
evaluation seeds/settings. A deterministic base may repeat its score; those
passes do not create extra independent test families.

The primary metric is balanced grounded success, the mean of supported-answer
success and correct missing-evidence response. A supported answer needs the
requested facts, correct units and citations without additional unsupported
assertions. Missing, invalid and truncated outputs fail. Report false
abstention, unsupported claims, citation errors, both-members-correct contrast
accuracy, tokens, latency and cost separately.

Exact reason-code subtype, missing-field labels and strict whole-record accuracy
are diagnostics. The primary score requires valid structure and reason category,
correct decision and requested value, and required source support. Pure absence permits empty citations;
every supplied quote must still match a supplied source. Cutoff and conflict
claims require their timestamp and conflicting-price proofs. Citation coverage
measures whether required proof appears; it does not establish precision
for every additional exact quote.

These metadata scoring choices were refined on development data before SFT and
final-test use. The dataset uses format version 2; evaluation version 3 owns the
active scoring policy. Retain earlier diagnostic scores with their original
policy rather than compare them silently with version 3.

Average popularity variants within questions, then aggregate within scenario
families. Estimate paired uncertainty across families for the mean training
effect and show all seed results. Three seeds and three cue variants do not
multiply the independent number of families. The controlled result describes
its scenario distribution; natural-source transfer needs the separate set.

A proposed practical target is at least five percentage points of balanced
grounded success, with a paired 95% interval supporting improvement. Lock the
threshold after development precision review and before training/test use.
This sample size does not guarantee it can resolve that effect. The popularity
diagnostic is high-minus-low unsupported assertions; reduced cue sensitivity
is a separate claim requiring its own measured paired effect.

The engineering gates are at least 95% valid development outputs, substantive
reviewed errors across at least five development families, no unresolved test
gold, a working artifact reload, and a complete training/evaluation cost
reservation. These are proposed operating rules. If formatting fails, fix the
renderer. If evidence is absent, correct answerability or retrieval. If prompts
or rules meet the deployment need, use them and seek a harder reviewed
development task before spending on SFT.

E1b, the optional pairing ablation, follows a useful E1 result. Both arms use
two-case conversations, the same underlying examples, context/answer budgets
and loss rules. One places related contrasts together; the other shuffles
unrelated cases. Preserve answerability mixtures and length buckets, and
randomize case order in both arms. Document attention visibility. Adjacent
records in a packed batch may be attention-isolated and are not automatically
a contrastive method.

E2, evidence revision, compares informative versus neutral checker feedback
under fixed source and tool/token budgets. Include the base model with the same
tools. Score final support, wrong-to-right repairs and right-to-wrong regressions
using hidden gold. A later memory experiment can test whether updates invalidate
superseded facts. Neither is required for the first competition result.

RL follows only if the reward separates useful behavior from formatting and
the runtime can train, save, reload, serve and synchronize weights. Tulu-style
staged baselines inform the sequence; DAPO/GRPO and CodeGym-style environments
are methodological references rather than ready-made GPU forecasting recipes.

## Models, runtime and track selection

| Model | Decision and reason |
|---|---|
| GPT-OSS-20B | Preferred OpenAI candidate if a bounded Halo SFT/export path and useful development errors are established. Open weights permit a reproducible trained artifact. |
| Inkling-2-Mini | Thinking Machines replication or primary fallback. A shipped one-H200 SFT recipe reduces engineering uncertainty. |
| Qwen3.5-4B | Existing engineering control and contingency. Its earlier smoke result does not establish superior forecasting. |

[Official OpenAI documentation](https://developers.openai.com/api/docs/models/gpt-oss-20b)
identifies GPT-OSS-20B as an Apache-2.0, fine-tunable open-weight model.
[Thinking Machines' Mini model card](https://thinkingmachines.ai/model-card/inkling-2-mini/)
also provides open weights. Their active-parameter counts do not determine
Halo's training memory or make equal token budgets equal compute.

Validate the documented [Mini H200 SFT path](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)
early. The shipped workload peaks at 84.23 GiB; it is not an H100-fit promise.
GPT-OSS's shipped SFT example is [multi-node EP16](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/examples/sft/gptoss/gptoss-20b-multinode-ep.yaml).
Our proposed short-context single-H200 LoRA SFT is an adaptation that must pass
its own gate. Its environmental-GRPO LoRA example is not a one-GPU SFT recipe.

For GPT-OSS, preserve compatible live frozen sinks when comparing native base
and trained policies: validate `reset_sinks: false`, `train_sinks: false`, a
supported Hopper attention backend and `packing: false`. Verify Harmony final
channel rendering and actual supervised tokens with the documented
`jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` SFT template, forced selection
and final-channel loss marker. An incorrect marker can mask every answer.
Any changed model preparation needs an explicit matched baseline.
See the [pinned model contract](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/agent-docs/models/gpt-oss.md).
Mini's pinned adapter-sync refusal keeps online/environmental RL outside the
initial plan. Train on reviewed final answers and source support, without
inventing hidden reasoning labels.

Run in the official Halo image and record its digest, actual imported Halo
path/commit, dependencies, model/tokenizer revisions, template, loss mask,
precision and native reasoning settings. The standard Modal example executes
the image's own Halo; do not assume local checkout changes were imported.
Keep datasets, caches, checkpoints and logs on verified persistent storage.
Require train, save, fresh-process reload and coherent generation before a main
run. A save path alone is not export proof.

Mini's initial runtime preview used its native high reasoning default. Its
documented compact `reasoning_effort: none` setting is the proposed extraction
operating point for matched training and evaluation. Verify the rendered
policy and measure output lengths before selecting it. A requested effort does
not prove the model obeys it. Keep the dataset seed fixed across training seeds.

The initial 4,096-token training cap covers the full row, including its answer.
It differs from the development inference cap of 4,096 prompt plus 2,048
generated tokens. Tokenize complete rows before dispatch, verify that shortening
retains required evidence, and reject overflow before test lock. Do not silently
truncate gold or configure an inference context smaller than its allowed output.

Select the primary family on development evidence by December 8. Prefer
GPT-OSS if its runtime, headroom and cost gates pass; use Mini if its path is
ready and GPT-OSS's is not. Stop an unproductive adaptation within the smoke
budget. Choose one primary entry before the final test: `ft-gpt-oss` for GPT-OSS,
`ft-inkling` for Mini, or `ft-hf` for the Qwen contingency. A secondary model is
replication evidence, not automatically another competition submission.
The manifest now names the `ft-gpt-oss` primary entry, following its successful
native gate and substantive base-development errors. The prior Qwen engineering
record remains attributed separately. Headline quality fields stay empty until
the registered three-seed comparison is complete.

Competition training runs through Halo on Modal. Tinker can provide development
screens and separately identified research comparisons. Its hosted baseline
is provider-specific until weight/rendering equivalence is verified; it cannot
replace the matched Halo base. Organizers explicitly say Tinker training does
not count as the Halo training contribution.

The [Tinker catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
offers the free Mini tier subject to balance/rate conditions. Existing API
access is verified. Its [GPT-OSS-20B retirement on December 14](https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/)
makes that hosted endpoint unsuitable as the longer study's dependency. Pin
and independently serve the artifacts used for prospective forecasts.

## Forecasting study and identification

The [forecast protocol](GPU_SOCIAL_FORECAST_PLAN.md) and
[operational configuration](gpu_social_study_config.json) own the implemented
collection, label settlement, reference forecasts and protected boundaries.
This research plan does not amend a locked panel.

The baseline-only operational pilot has eight AWS/Azure on-demand contracts,
55 daily UTC origins from December 8 through January 31, and a February 9
UTC analysis gate. It verifies collection and scoring. Stable rate cards are an
operational control and may provide little room to beat persistence.

The original pilot remains unchanged. A separate native provider-history worker
is deployed on the shared clock's previously idle 17:10 UTC tick, starting
December 8. Its immutable source lock is
`384ad7597cc385140861f85f521bf0fe9a7864528789f1a3da6e31fb6446c524`.
It has an $8 reserve, bounded daily capture and no retries or backfill. The
original index snapshot is stale and has no currently qualified price records.

The separate advertised-ask monitor follows six fixed US secure Lium
A100/H100-80GB offers and one Azure meter control. Its lock is
`ac1c29ce787a8aacee3638c61d25e644c62dc276845e1db6b1475aad45d7a9b5`.
It issues persistence forecasts at 19:30 UTC for December 8–January 31 origins,
using that day's 17:00–19:00 quotes, and settles after the target day ends at
00:30 UTC. The first possible seven-day settlement is December 16 UTC. No
forecast or target has yet been recorded. The only executed algorithm is
persistence; the numerical arm is explicitly unfit and falls back to it.

This monitor targets literal provider-reported asks. Tax, OS and tenancy terms
remain unknown; its observations do not qualify the old exact-contract panel.
Missing or changed-identity offers remain gaps. Raw-source LM training and
public history redistribution are not enabled. Durable issuance receipts and
hash events support later vintage audits; the daily intake heartbeat is
configured to archive independently timestamped Modal logs and call IDs.
The monitor has a $2 reserve, with another $6 for the fixed-resource shared
clock. Deployment and an actual 256MiB unused-slot clock probe passed while
preserving the original index state.

The main model comparison remains:

| | Price history | Same price history plus X/news |
|---|---|---|
| Untuned base | U0 | U1 |
| Halo forecast SFT | T0 | T1 |

U1 and T1 receive identical origin packets from one frozen retriever/extractor.
T0 and T1 receive the same realized-price supervision, optimization budget and
validation search; neither gets an extra grounding loss in this comparison.
Select and freeze one evidence reader for both social arms, or register a
separate reader ablation with the forecaster fixed. Improving only T1's reader
would mix input quality with forecast-training effects.

Report T1 versus T0 for social value in the trained model and T1 versus U1 for
training value with social inputs, alongside U1 versus U0 and T0 versus U0.
Compare against persistence, empirical intervals, the fixed ridge reference,
and a numerical model with versus without extracted events. Development data
choose the strongest price-only reference and primary instrument cohort.

Primary forecast scoring is paired seven-day q10/q50/q90 pinball in
USD/GPU-hour. Also report median error, 80% interval coverage/width, shorter
horizons, changed/unchanged prices, announced/unannounced changes, provider and
contract slices, failures and observed cost. Invalid, absent and timed-out
predictions receive the same frozen history-only fallback and stay in primary
scoring. Missing truth stays missing; no forward-filled or zero-price labels.

After the target UTC day ends, settle its label using the first qualifying
quote captured within that target day's registered 17:00–19:00 UTC window.
Preserve revisions separately. Use paired
calendar-aware origin blocks across contracts that respect overlapping horizons
and serial dependence. Quantiles, contracts and seeds do not create new
independent market shocks. Select the longer study's block policy and practical
effect threshold on development data; seven daily origins and seven weekly
origins are different calendar spans.

The proposed confirmatory calendar has 26 weekly origins from February 7 to
August 1, 2027, with analysis after August 10 UTC. Before registration it needs at
least eight contracts across three providers, 56 days of eligible history,
observed price variation, cleared data, actual frozen artifacts,
reload/generation proof and development precision/power review. Assess spot
or marketplace cohorts separately from stable on-demand quotes. If readiness
misses the first cutoff, register a future calendar rather than backdate it.

Even verified historical input vintages do not exclude later facts in pretrained
weights. Historical LLM forecasting is exploratory unless pre-origin weight
provenance is established. Freeze prospective weights and model selection
before the first origin; do not update models using that test's outcomes.
Forecast training labels must have settled before their training cutoff. Use
chronological splits, purge at least the maximum seven-day target horizon
across boundaries, and quarantine source/event duplicates spanning them.

## Budget and platform roles

The initial proposed envelope is $200 Modal plus $5 Tinker. It is a set of
ceilings, not a claim that both model families will fit or an instruction to
launch every stage. Use measured training and generation throughput to reserve
the complete run, evaluation, CPU/RAM/storage and contingency cost first.
Each GPU job uses one H200. Two independently capped development jobs may overlap
after their costs are reserved; the final seed pairs run sequentially.

The current primary/development/auxiliary reservations total $83.95 within the
$100 primary-work ceiling. They include all three primary pairs, fixed final
controls, owned-format transfer, clean reproduction and the retained
pre-response UUID failure and a $3 fresh portable-training-command check. A separate $3 from the conditional replication
allocation bounds one Mini adapter-only engineering reload at 2,048 tokens on
the same two old training-case prompts. It changes no primary selection and
cannot establish held-out Mini quality. No further Mini run follows from that
gate alone. Reservations and modeled costs remain separate from invoices.

The unmodified upstream convention suite recorded 763 passes, three failures
and four skips. The unresolved checks concern a CPU BF16 routing-gradient
cosine threshold, Gloo stall timing and gVisor's missing
`/proc/self/clear_refs`. They remain disclosed validation limits.

| Allocation | Proposed cap | Purpose |
|---|---:|---|
| Tinker development screen | $5 | At most 96 completions |
| Modal runtime gates | $15 | Both candidate load/train/save/reload/generation checks |
| Primary Halo study | $100 | SFT, three seeds and matched evaluation |
| Conditional second-family replication | $60 | Repeated comparison if readiness and remaining budget permit |
| Modal reserve | $25 | CPU/RAM/storage, reproduction and failures |

The controlled test has 480 presentations per evaluation pass. Three paired
base/SFT evaluations use four distinct checkpoints and six passes, giving
2,880 completions for one family or 5,760 for both. At the 2,048 output-token
cap, both families could consume 11,796,480 generated tokens.
Measure actual throughput and length distributions before committing. Complete
the primary comparison before optional model comparisons.
Narrow or omit secondary work before final-test lock if it will not fit.

The verified account snapshot has the full $200 Halo Modal grant within a
larger workspace balance. Existing Tinker funding is from the Iterate hackathon.
OpenAI API, HF and OpenRouter balances are optional reserves;
OpenAI's Halo code issuance is exhausted. Baseten's $100 Model APIs plus $100
sandboxes matches its advertised $200 structure; another extra $200 is not
established. The prepared Tinker research-grant application is separate and
unsubmitted. The project does not depend on its award.

Firecrawl collection retains its existing 6,000-credit lifetime gross ceiling,
including the initial conservative 175-credit debit, a 5,825-credit prospective
ledger and a 40-credit daily ceiling. Refunds do not expand those limits.
Reserve before calls and retain unresolved charges. Current account balance
and this study's remaining budget are separate records. Account-administration
research is not evidence intake. Do not infer a fresh remaining balance from
an older receipt.

Modal and Firecrawl remain the intended substantive partner tracks. Hugging
Face hosts permitted reproducible model/data artifacts. Baseten and White Circle
are optional, bounded inference or secondary grading extensions after core
results; credit activation alone does not justify a best-use claim. A secondary
grader must be calibrated against independent gold and cannot supply future
price truth. No initial experiment needs a new purchase.

## Work schedule and deliverables

| Pacific date | Work | Exit condition and reason |
|---|---|---|
| December 6 | Integrated plan and source/runtime review | Explicit claims, ownership and budget gates |
| December 7 | Review the 16-case screen; build case/gold specifications; bounded native runtime checks | Valid outputs, meaningful errors and a usable artifact path |
| December 8 | Choose one primary family; freeze family splits, test, prompts and training recipe | Model/test choice precedes test outcomes; projected full cost fits |
| December 9–10 | Primary Halo SFT and three-seed matched evaluation | Every run and failure retained; no test-based retuning |
| December 11 | Conditional replication or transfer diagnostics | Primary result complete first; optional work fits the reserve |
| December 12 | Artifact reload, clean-checkout reproduction and draft writeup | Public-data route, model card, scripts and attribution ready for review |
| December 13 | Final review and authorized publication with buffer | Code/model/data/writeup/X link complete before 11:59 p.m. Pacific |
| After the deadline | Continue the existing reference pilot and readiness-gated longer study | Forecast claims follow matured outcomes and the registered analysis gate |

These dates are conditional work targets. Missing data, runtime or precision
gates reduce the claim, not the standard of evidence. The earliest December 8
UTC origin targets December 15 for seven-day truth, settling December 16 at
00:10 UTC, or December 15 at 4:10 p.m. Pacific, if all captures and issuance
qualify. These outcomes arrive after the competition deadline. Source staleness can delay them
further. The headline competition result therefore centers on grounding.

The package should contain a documented controlled benchmark and any cleared
natural-source validation; model/adapter and native evaluation recipe; all
seed scores and family-level uncertainty; exact source/data/model versions;
cost and failure accounting; the source-vintage audit; and a reproducible
prospective protocol. Include negative results and general-regression checks.
Final public artifacts must be usable without private API tokens. A live X feed
is a demonstration; a frozen permitted benchmark is the reproduction input.

The final release requires the public fork, model/data on Hugging Face, public
writeup and X post, accurate manifest and attribution. Prepare and test these
privately before requesting the participant's final publication instruction.
Keep `final_review` false until that final review. Freeze the competition release
at its deadline; later research has its own versions and prospective records.

## Risks and decision rules

| Observed problem | Response |
|---|---|
| The base model or rules solve the development task | Report the ceiling; broaden independently reviewed development cases or test bounded evidence revision |
| Gold is ambiguous or a grader rewards format alone | Repair labels/grading before optimization; never expose unresolved gold as a final endpoint |
| One-GPU GPT-OSS adaptation is unproductive | Stop at the runtime cap; use the ready Mini path or the existing Qwen contingency before test lock |
| Natural-source permission or labels are missing | Limit the deadline claim to owned controlled fixtures and report transfer as pending |
| A checkpoint saves but cannot reload or generate | Treat the run as incomplete; preserve logs and fix the artifact path before repetitions |
| Three-seed training plus evaluation exceeds the cap | Redesign on development estimates or omit secondary replication before test lock |
| SFT is negative or inconclusive | Publish the measured limitation; do not choose a favorable seed or keep tuning against the test |
| Prices show too little variation | Retain the operational finding; choose a separate qualified variable-price cohort on development data |
| Historical input timing is valid but weight timing is not | Label the retrospective LLM result exploratory and rely on frozen prospective evaluation |

## Provenance and idea attribution

The project borrows the experimental discipline of [paired SQL contrasts](https://discord.com/channels/1358799299605037277/1576294525549281411/1577780972194369709),
[following current documentation](https://discord.com/channels/1358799299605037277/1576293198131634326/1578112525713805333),
and [repairing entity-confused evidence](https://discord.com/channels/1358799299605037277/1576294525549281411/1578301548327473154).
[Versioned agent memory](https://discord.com/channels/1358799299605037277/1576294459317158229/1578068875902460015)
motivates a later revision task. These are public idea references; private
team code is not used. The GPU contract benchmark, time qualification and
matched forecasting design remain this project's specific contribution.

The [organizer's submission guide](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8)
owns the deadline and release process. The [Thinking Machines channel clarification](https://discord.com/channels/1358799299605037277/1576292064654524527/1577479443645997209)
distinguishes Halo training from Tinker training. Operational details remain
in the forecast protocol; earlier method exploration remains in the
[post-training assessment](GPU_POSTTRAINING_INTEGRATION.md).
