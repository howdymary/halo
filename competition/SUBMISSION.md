# GPU rental fact grounding and abstention with GPT-OSS

Track: **ft-gpt-oss** · Model: **openai/gpt-oss-20b** · GPU: **H200**
Partner tracks: **Modal, Firecrawl** · Team lead: **@howdymary** (solo)
Final public-fork branch: **work** (publication pending)

Halo LoRA SFT teaches supported GPU rental fact extraction, literal evidence
quotes and appropriate abstention. Owned fictional fact families are split
between training, development and test; question and source grammars are shared
and disclosed. Recipe A was selected on development before final testing.
The scorer requires valid schema, decision, requested value and supporting
evidence; exact reason labels are separate diagnostics.

Across the registered seed pairs, family-balanced grounded success increased
from **0.7791666666666667 to 0.9583333333333334**. The paired family-bootstrap
interval for the difference is **[0.11456597222222223, 0.24376736111111086]**,
conditional on the fixed checkpoints. Missing, invalid and truncated responses
remain failures. Per-seed points, all family effects, regressions and original
failed attempts accompany the results.

The task-specific rules parser scored **1.0** on the controlled test. SFT
therefore demonstrates improved learned behavior without establishing
superiority to rules. The separate unseen-format/fact check is inconclusive:
its interval spans zero, and trained outputs include non-JSON-object responses.
Native SFT inference uses more tokens and wall time; literal citation precision
also regresses for some checkpoints. No natural X/news reliability,
popularity-susceptibility improvement or seven-day forecasting gain is claimed.

The independent prospective pipeline captures source versions, locks
pre-origin packets and settles target-day labels after the day ends. Fixed-offer
advertised-ask persistence monitoring and provider history collection are
deployed. These are infrastructure and baseline studies; mature price/social
forecasting outcomes remain future work. Historical availability, contract
identity, quote units, reuse rights and pretrained-weight timing constrain
retrospective evidence.

An independent offline reader-to-signal bridge preserves claim provenance,
literal quote offsets and typed abstentions/rejections. Its 19 targeted CPU tests
and Ruff passed in the pinned image. It emits review-pending candidates only;
it performs no model calls or live-worker integration and establishes no social
forecasting result.

Training uses `bash competition/run_gpu_evidence_training.sh` with a new
output under verified persistent scratch and the registered seed. The separate
clean six-pass evaluation matched the original result in a conservatively
reported **128 minutes**. The initial cold training wrapper failed before
updates; its corrected IPC handling passed CPU validation and a fresh full
720-row, 90-step training run. That run took 345.850 seconds end to end and
reproduced the original seed-17 weight/configuration bytes. Both cold attempts
remain retained. Public model revisions and the final evaluation command await release.
See `GPU_PROJECT_PLAN.md`, `GPU_EVIDENCE_CONTROLS.md` and the retained artifacts.

**Platforms used.** Modal runs Halo training, evaluation, validation, artifacts
and bounded source monitoring. Firecrawl retrieves X API records, archived
bodies and web sources; retrieval alone grants no training or redistribution
rights. Tinker supplied a separate Iterate-funded development screen.
Baseten and White Circle are not claimed as substantive platform entries.

The work builds on Halo, pinned GPT-OSS and Inkling-2-Mini, earlier Qwen
engineering, Tinker cookbook serialization, the pinned mochi-demo forecasting
project, Pacific Machines gpu-price-pack, Hubbard GPU Price Tracker and GPU
Rental Prices. Versions and attribution are recorded in the manifest/artifacts.

## Acknowledgment

@howdymary confirmed acceptance, read the Terms and competition README, and
confirmed solo participation on 2026-12-05. The App is installed only on the
selected private repository and copies pushed branches about every 30 minutes
without a reply. Final code, model, data and writeup must be public. The current
organizer deadline is December 13, 2026, 11:59 PM Pacific, as recorded in the
upstream competition branch and organizer submission guide.
