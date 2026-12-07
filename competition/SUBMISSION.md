# Evidence-grounded GPU rental forecasting and social posts

## Track

- Track: ft-hf; model: Qwen/Qwen3.5-4B
- Best-use tracks: Modal and Firecrawl
- Team lead: @howdymary (solo)
- Final public-fork branch: work (public fork pending)

## Method and status

The project extends the existing GPU rental-price forecaster with evidence
grounding and abstention for sourced social posts. It distinguishes advertised
USD/GPU-hour rates from availability, announcements, hardware specifications,
and transactions. Supporting quotes must match the provider, SKU, region,
contract, and observation time. Newly collected posts cannot enter historical
forecasts.

The current phase retains API responses from X search and provider timelines,
plus GPU pricing and announcement pages. The index stores raw-file pointers,
content hashes, publication metadata, and current observation times. Exact and
near copies, sources, events, families, and post references are grouped before
provisional split assignment. These are unqualified candidates: source review,
event labeling, rights review, and supervision remain pending. The
[forecast plan](GPU_SOCIAL_FORECAST_PLAN.md) separates social-data value from
post-training value on matched future cases. The joined price/evidence panel
and candidate comparisons in `gpu_grounding_model_plan.json` remain pending.

The earlier retained-data Halo smoke adapter is saved. Its single development
comparison did not improve seven-day pinball. No grounding or abstention gain
is reported. Protected November observations and the prospective panel remain
outside this work; the retained historical corpus has no social inputs.

## Reproduction and reused work

`competition/modal_grounding_data.py` validates and indexes private raw captures
inside the immutable Halo image. `competition/modal_gpu_forecast.py` runs the
prior forecasting check. Public model, data, evaluation, and reproduction
artifacts remain pending; no final rerun command is claimed.

The forecasting work builds on Halo, Qwen3.5-4B, `howdymary/mochi-demo` at
`cd03a8e71a2a693ab898f67b70b46ecd0c27b89d`, Tinker cookbook serialization, and
Pacific Machines gpu-price-pack. Compilation and component rights remain in
the source audit. Native assistant-span SFT differs from Tinker's candidate CE.

## Platforms used

Modal runs validation, private corpus storage and indexing, and the prior H100
smoke training. The original forecasting volume is read-only. Firecrawl supplies
X API records through AnyAPI and ScrapeCreators and retrieves source pages.
Baseten and White Circle have credit setup recorded but no substantive project
experiment yet. The earlier synthetic trial is archived in `competition/trial`.

## Limits

No new quality, social-signal, engagement, or Halo speed improvement is measured.
Provisional splits need event/family review and a separate temporal protocol.
The full Halo conventions failure log for Modal port and `/proc` restrictions
is retained in `competition/artifacts/conventions-modal.log`.

## Acknowledgment

- @howdymary accepted the rules on 2026-12-05, confirmed acceptance, read the
  Terms and competition README, and confirmed solo participation.
- The App is installed only on the selected private repository and copies
  pushed branches about every 30 minutes without a reply.
- Final code, model, data, and writeup must be public. The current organizer
  guides and upstream competition tip set Dec 13, 2026, 11:59 PM Pacific:
  https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8
