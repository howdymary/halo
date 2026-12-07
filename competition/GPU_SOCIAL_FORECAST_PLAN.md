# GPU price forecasting with X and news

The [integrated project plan](GPU_PROJECT_PLAN.md) owns the current research
sequence, model selection, grounding benchmark and proposed budget. This page
owns the forecasting and collection contract.

Status: initial coverage audit completed and collection pipeline deployed, December 6, 2026 Pacific. Study namespace: halo-social-forecast-v1. The audit found no verified historical price/evidence training joins. Model training and forecast-quality claims remain pending. See `GPU_SOCIAL_COVERAGE_REPORT.md`, `gpu_social_study_config.json`, and `artifacts/gpu-social-study`.

## Research question

Can an open model trained with Halo use information from X and news to improve GPU rental-price forecasts over the same model trained on price history alone?

Test social information and post-training separately. A better evidence extractor is a useful component result; a forecasting claim also requires lower error against future prices. The study estimates predictive value, rather than proving that posts cause prices.

The target is advertised rental cost in USD per GPU-hour at one, three, and seven calendar days. Seven-day quantile pinball loss is the primary forecast endpoint. Keep spot, on-demand, reserved, marketplace asks, and executed transactions separate. Begin with USD-denominated quotes; any later currency conversion needs contemporaneous FX and an explicit tax basis. Start with A100/H100 contracts with usable histories; add H200, Blackwell, and AMD only when their data pass the same rules.

## Existing assets and the first gate

The initial intake contained 1,747 distinct X posts, 145 source pages across 38 hosts, a 94-URL official-source inventory, and a retained price-only training export. The expanded X feed now contains 1,886 distinct posts. These remain source candidates. The historical price corpus has no qualified social/news inputs, and its old peer-price-context comparison did not establish an improvement.

The first gate is a coverage table joining exact price contracts to eligible X/news events by forecast date. Choose roughly eight to twelve contracts from at least three providers using identity, coverage, and history rules before examining forecast scores. Statistical precision remains a separate readiness gate.

Audit existing retained captures before spending credits collecting duplicates. Newly downloaded material with an old publication date cannot enter an old forecast without qualification. A historical reconstruction needs an independently verified content version and historical availability proof; otherwise use the source only from its current observation time.

## Data intake

| Priority | Data | Sources and intake | Role |
|---|---|---|---|
| P0 | Price outcomes and own-price history | Retained audited provider histories; exact provider catalog/price endpoints; versioned AWS price lists; AWS Spot history if authorized | Numeric training labels and forecast evaluation |
| P0 | Contract identity | Provider offer/specification pages and NVIDIA/AMD references | Provider, GPU variant/VRAM, PCIe/SXM/NVL, node GPU count, region, billing unit, included resources, currency, tax, commitment and tier |
| P1 | X | Working Firecrawl AnyAPI search and ScrapeCreators timelines; official X archive API only if its access is needed and configured | Pricing announcements, supply/demand, launches, shortages, delays and outages |
| P1 | Provider and manufacturer news | Existing blogs/newsrooms, changelogs and permitted feeds; follow original linked announcements | Dated statements and effective dates |
| P2 | Independent news | GDELT for discovery and metadata; publisher pages and permitted feeds; seed DCD and expand technical/business reporting | Broader reporting, disagreements, corroboration and syndication |
| P2 | Availability | Provider catalog status, offer counts and status pages where available | Context distinct from the price label |
| P3 | Other social and controls | Reddit/Hacker News, macro and energy release vintages after the core study | Separately registered extensions rather than extra features in the first confirmatory test |

Inventory every existing URL in the [intake register](gpu_forecast_intake_plan.json). Cloud coverage includes AWS, Azure, CoreWeave, Crusoe, Fluidstack, GCP, Hyperstack, Lambda, Nebius, Oracle, OVHcloud, Runpod, Scaleway, Together, Vast and Verda. A registry entry establishes neither an available offer nor permission to use its text.

Expand X using date-bounded provider/SKU queries over periods that actually overlap price labels. Include official accounts and independent users. Resolve organization identity using official domains and stable account IDs where available. Do not select only popular posts or search retrospectively for events that preceded the largest observed price moves. A capped cursor leaves an explicitly incomplete interval.

AWS documents a ninety-day Spot history, filtered by instance, operating system and Availability Zone. Its bulk price-list inventory also has versioned records. Neither route establishes which GPU products have adequate price variation or that a version's effective date was its publication date. GDELT provides discovery and derived news datasets; it is not a blanket license to republish articles. [AWS Spot history](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances-history.html), [AWS price-list files](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/bulk-api-reading-price-list-files.html), [GDELT datasets](https://gdeltproject.org/data.html).

## Time and provenance

Maintain separate publication, edit/version, event, effective, retrieval and first-observed timestamps. Each feature needs an availability basis and must be available by its forecast cutoff. Current X likes, views, repost counts and follower counts cannot become historical engagement measurements. Preserve shortened-link resolutions and the exact version of every referenced document.

X search returns the latest edited version, so creation time alone does not establish the historical body. Its official archive endpoint requires developer access and a bearer token; our existing Firecrawl route is already working, but archive completeness and edit history still need qualification. Firecrawl could not retrieve the X documentation here, so these details were checked through the web fallback. [X search integration](https://docs.x.com/x-api/posts/search/integrate/overview), [X full archive](https://docs.x.com/x-api/posts/search/quickstart/full-archive-search).

For example, the DCD report dated June 9, 2025 describes an AWS change effective June 1. That report cannot help a June 1 forecast merely because its subject is a June 1 price. Preserve the original announcement date separately. [DCD report](https://www.datacenterdynamics.com/en/news/aws-cuts-costs-for-h100-h200-and-a100-instances-by-up-to-45/).

Keep immutable raw captures and content hashes, normalized documents, price observations, reviewed events, origin feature packets, predictions, and first-vintage truth in separate tables. Extract article spans separately from navigation, advertisements and related-story recommendations; today's sidebar on an old article is not historical evidence. Access, retention, training and public redistribution require separate source decisions. Final competition data must support the public reproduction requirements; resolve that before training on restricted text.

## Forecast contract

Keep the legacy collector-day median benchmark separate from the new individual-provider contract panel. Never pool their labels.

New-panel convention: observe the first compatible index quote retained during 17:00–19:00 UTC, freeze features at 19:00 UTC, and finish issuance by 20:00 UTC. `quote_at` is the actual index-response observation time. Provider-check timestamps remain separate; both the source snapshot and provider check must be from that UTC day. This measures the advertised index quote and does not establish a fresh direct provider transaction. The target is the first compatible retained quote from the same window on origin plus one, three or seven days. Settle after that target day ends, retaining the first vintage and subsequent revisions separately. Freeze these choices with the cohort before issuance.

A missing source, failed request, or unavailable machine is not a zero price. Retain a valid advertised quote even when inventory is unavailable, recording availability separately. No forward-filled target labels. Report missing truth, disappearing contracts and collection outages. Checkpoints, retrieval rules, extraction models, normalizers, calibration and feature selection use eligible training/development data only.

Use expanding chronological training and validation, then an untouched later test period. Training labels must mature before the next period's cutoff. Purge at least the maximum seven-day label horizon across boundaries, and quarantine duplicate/event families that span them. The corpus index's current hash split is a review aid, not the forecast test split. Foundation-model pretraining may contain facts from a retrospective period; record revision/release information and use a frozen prospective test for the strongest claim.

## Model and supervision

First post-train the evidence component to extract supported events, exact quote spans, affected entities, effective dates, relevance and conflicts. Include missing, stale, contradictory and wrong-identity evidence. Abstention means declining an unsupported claim; it must not remove difficult cases from forecast scoring. When social evidence is insufficient, retain a flagged price-only forecast.

A forecasting training row contains only origin-available price history and evidence; its label is a matured realized quote or its registered categorical encoding, and the model predicts a price distribution. Never use an LLM-generated opinion as a price label. Preserve the existing evaluator and frozen support for the retained benchmark. Register a distinct representation if the new contract panel needs different support.

Run a numerical quantile forecaster with and without extracted events alongside the direct Halo model. This establishes whether text features help even when an LLM is not the numerical predictor. For the forecast factorial, freeze one retriever/extractor and materialize identical origin packets for U1 and T1. Inputs contain its predictions and allowed evidence, without gold labels or reviewer notes. T0 and T1 start from the same base weights with identical realized-price supervision, optimizer/update budget and validation search; neither receives an auxiliary grounding loss in this comparison. Train and assess grounding separately, then compare base versus trained extractors as a separate system experiment. Use native rendering and the same evaluation cases across arms.

Keep Qwen3.5-4B as the existing engineering control in ft-hf. Given the goal of showing work to OpenAI and Thinking Machines, prioritize GPT-OSS-20B for the next readiness check and Inkling-2-Mini for a separate SFT replication. The [model-choice and outreach assessment](GPU_MODEL_CHOICE_AND_OUTREACH.md) records the rationale, runtime limits and published contact routes. Candidate comparisons still require bounded training, saving, reload and generation checks. Details live in [the model plan](gpu_grounding_model_plan.json). A model being novel or in a partner track is not evidence it forecasts better.

The [post-training integration assessment](GPU_POSTTRAINING_INTEGRATION.md) maps Tulu 3, DAPO and CodeGym ideas to a source-verification and revision task. Start with grounding SFT and a possible offline verified-reward branch. Our text-only Qwen3.5 smoke path cannot directly enter online/environmental GRPO without a serving and weight-sync bridge. Those methods remain proposed; they do not supply missing historical price labels or amend the locked pilot.

## Experiments

| Arm | Model state | Inputs | What it tests |
|---|---|---|---|
| P | Persistence | Price history | Point forecast repeated across quantiles |
| PE | Empirical persistence residuals | Price history | Fixed fallback distribution |
| N | Empirical log returns | Price history | Simple distribution reference |
| NQ | Fixed ridge model with held-out residual calibration | Price history | Preselected numerical reference; explicit fallback until history is sufficient |
| U0 | Untuned base | Price history | Prompted model baseline |
| U1 | Same untuned base | Price plus X/news | Value of retrieval without post-training |
| T0 | Halo fine-tuned | Price history | Matched training control |
| T1 | Halo fine-tuned | Price plus X/news | Main proposed system |
| NX | Same numerical model family | Price plus extracted events | Value of events outside direct LLM forecasting |

Social uplift is T1 versus T0. Post-training uplift is T1 versus U1. Also compare T1 with the preselected strongest price-only reference. Match semantic training cases, three seeds, hyperparameter-search count, target membership and evaluation settings. Record tokenization, trainable parameters and compute differences.

Then split X only, news only and both. Compare base versus post-trained extractors under the same downstream forecasting recipe. Use timestamp-valid irrelevant/stale evidence and feature-removal controls. Keep scheduled announced price changes separate from unannounced changes; report stable-price periods too. These comparisons test predictive information and must not be presented as causal identification.

## Evaluation and success

Primary: paired seven-day mean q10/q50/q90 pinball in USD/GPU-hour on identical cases. Secondary: one/three-day pinball, median MAE, 80% interval coverage and width, changed/unchanged and provider/SKU/contract slices, invalid outputs, missing truth, latency and observed cost.

For evidence, score supported-claim precision, citation entailment, answer coverage, correct abstention and false abstention on answerable cases. Inspect at least one hundred training examples and independently review held-out gold labels. Separate real-source examples from controlled evidence-removal cases.

Choose the practical minimum improvement and final evaluation length using development data before opening the test. Select the strongest price-only reference using development data only. A positive forecast claim requires a predeclared meaningful improvement with a paired 95% confidence interval supporting superiority against T0, plus comparison with the numerical/persistence references and no concealed coverage or failure regression. Use origin blocks jointly across contracts for uncertainty, with block length respecting overlapping seven-day horizons. Training seeds, paraphrases and several contracts on one date do not create independent market shocks. Inconclusive and negative results remain valid outcomes; do not stop when an interim score looks favorable.

Invalid outputs, timeouts and missing predictions receive the same frozen persistence-distribution fallback built only from origin history and remain in primary scoring. Report their flags, frequency and fallback calibration status alongside the system result. Valid-output-only scores are secondary. Missing future truth remains pending and is never replaced with a favorable outcome.

## Delivery sequence

| Stage | Target | Exit condition |
|---|---|---|
| Source and overlap audit | December 7 | Intake register complete; qualified price histories, source rights, timing gaps and eligible cohort identified |
| Dataset and protocol | December 8–9, conditional on the audit | Frozen temporal protocol, reviewed evidence examples, public-reproduction route, paired cases and matured price-label inventory |
| Baselines and Halo pilot | December 9–11, conditional on data readiness | Base/numerical baselines, successful train-to-reload smoke, then matched repeated runs where eligible data exists |
| Competition package | December 12–13 | Full audit and any readiness-qualified grounding/short-horizon results; report absent results explicitly; private review before public publication |
| Prospective forecasting study | After models and protocol are frozen | Capture, issue and settle the new independent panel; fixed analysis gate based on development precision/power assessment |

The competition cutoff is December 13, 2026 at 11:59 PM Pacific. Fresh seven-day daily outcomes from the current December 7 UTC captures do not mature soon enough under the proposed end-of-day settlement rule. Verified historical vintages could support a clearly labeled retrospective study. Otherwise the deadline deliverable is a grounded-evidence model and a measured short-horizon pilot; the seven-day social-value claim needs the longer study. [Organizer submission guide](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8).

Give this study a separate namespace. Preserve protected November 7–13 outcomes and the existing v6, v15 and v19/v20/v21 prospective registrations. Old scheduled-run documentation is not a current live-state check. No existing panel is amended by this plan.

## Platforms and operating limits

Firecrawl handles retrieval, exact X records and source snapshots. Modal stores immutable datasets and runs Halo preparation/training/evaluation. Hugging Face holds pinned model artifacts and the eventual permitted public dataset/model. Baseten can serve a bounded inference comparison; hosted endpoints with unknown weight revisions are additional references outside the matched before/after controls. White Circle can provide a secondary grounding grader calibrated against reviewed gold labels; it does not supply future price truth.

The initial historical intake has a conservative 175-credit Firecrawl debit, including unresolved requests. Ongoing intake allows four targeted X calls per day, twenty native records per call, rotating six query families over a bounded recent interval. At five credits per call, that is twenty credits and at most eighty raw post records per day before deduplication. Any extra news-body retrieval shares a forty-credit daily cap. The study has a six-thousand-credit lifetime ceiling, leaving 5,825 credits in the prospective ledger. Reservations are committed before API calls; unresolved charges stay reserved and refunds never expand the budget. Capped intervals remain incomplete.

Public price-index and GDELT metadata collection use bounded direct HTTP reads on Modal. The schedules capture at 17:30 UTC, issue at 19:10 UTC, and settle at 00:10 UTC. X collection uses a Codex daily follow-up at 09:00 America/Los_Angeles because the working connector is available there. Connector runs depend on the desktop being available; a missed run stays a recorded gap. Collection stops on August 12, 2027 UTC. Native paid X/AWS routes remain disabled until bounded separately. Preserve Modal credits for repeated model comparisons and reproduction. Credit redemption alone does not qualify as substantive partner use.

The reference-only operational pilot covers December 8, 2026 through January 31, 2027, with a February 9 analysis gate. Its deterministic cohort uses at most eight complete A100/H100 on-demand identities, selected from metadata without examining scores. It may have fewer than three providers and cannot establish the main social-signal claim. NQ requires fifty-six days of history, enough matured fit pairs, and separate calibration data; earlier origins receive the frozen flagged fallback.

The X feed retains engagement as captured, including missing counters. Daily searches keep two broad queries and two engagement-filtered queries as separate sampling strata. Initial attention thresholds are one hundred likes, twenty-five reposts, or ten thousand views; these prioritize review and do not define price impact. Future attention inputs require actual counter snapshots available before each cutoff. Growth rates need repeated captures of the same post. Current popularity cannot enter an old forecast, and capped query samples do not estimate all X activity. Register attention-feature ablations before the test; retain source/event duplication controls and distinguish a post about a price move from a post preceding one.

The main cohort also needs enough observed price variation. Stable hyperscaler on-demand rate cards may provide little opportunity to improve over persistence in seven days. Use development data to assess a separate spot or marketplace cohort with qualified identity and units; choose and freeze the primary instrument family before the confirmatory test. The on-demand pilot establishes collection and scoring behavior.

The proposed confirmatory calendar has twenty-six weekly origins from February 7 through August 1, 2027, with analysis no earlier than August 10. It remains a draft until the readiness gates are met. Require at least eight contracts across three providers, adequate source coverage, qualified training data, actual pinned base and trained artifacts, reload/generation proof, and a recorded development precision/power assessment. Protocols bind model revisions, numerical configuration, and builtin implementation hashes. If readiness misses the first cutoff, register a new future calendar rather than backdate forecasts.
