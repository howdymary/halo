# GPU rental-price forecasting with timestamped social evidence

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: Modal and Firecrawl
- Team lead: @howdymary (solo)
- Branch of the public fork for the final code: work (public fork pending)

## What changed and why

Adapt the existing GPU rental-price forecaster to Halo. Preserve its
source/provider/SKU/region/node identities, frozen price support, and 1/3/7-day
horizons. The target is advertised daily rental quote medians in USD/GPU-hour.
The converter verifies retained data, source code, protocol, and audit hashes,
preserves chronological splits, and separates development prompts from labels.
Previously reused retrospective dates are validated without exporting them.
Protected November observations and the prospective panel remain outside this work.

The social component checks publication and first-observed timestamps, exact
quotes, content hashes, target identity, semantic review, and event duplication.
It distinguishes announcements from observations and queues sourced forecast
posts. The retained historical training corpus has no social inputs.

## Result and reproduction

Actual-data validation and the bounded Halo adaptation passed; the adapter is
saved. The single development diagnostic did not improve seven-day pinball;
no forecast-quality or optimization improvement is reported in the manifest.
The Modal launcher is `competition/modal_gpu_forecast.py`; the Halo recipe is
`competition/gpu-forecast-smoke.yaml`. Full public reproduction artifacts remain
pending. The earlier synthetic bug-report trial is archived under
`competition/trial`; its metrics are not forecasting results.

## What it builds on

Halo, Qwen3.5-4B, the existing `howdymary/mochi-demo` forecasting source pinned at
`cd03a8e71a2a693ab898f67b70b46ecd0c27b89d`, Tinker cookbook decision serialization,
and Pacific Machines gpu-price-pack (CC BY 4.0 compilation; component rights
retained in the source audit). This uses fresh Halo adapters: native rendering
and assistant-span SFT (including native prefill) differ from the original
candidate-only Tinker CE continuation.

## Platforms used

Modal runs the immutable Halo image, validation, persistent logs, and bounded
H100 training. The original retained data volume is mounted read-only.
Firecrawl supplies social-post discovery metadata; captured candidates remain
unqualified until their source and target identity pass review.

## Limits

No new forecast-quality, social-signal, engagement, prospective, or Halo speed
improvement is measured. Advertised rates do not establish transactions or
guaranteed rentable capacity. Final public model/data/writeup remain pending.
The full Halo convention run encounters Modal port-range and `/proc` restrictions;
its failures are retained in `competition/artifacts/conventions-modal.log`.

## Acknowledgment

- Rules read and accepted by: @howdymary, 2026-12-05.
- Participant confirmed acceptance, Terms and competition README read, App
  installed only on the selected private repository, and its branch-copying
  behavior (about every 30 minutes, without a reply).
- Participant confirmed solo participation and public final code/model/data/writeup.
- Current organizer guides extend the cutoff to Dec 13, 2026, 11:59 PM Pacific:
  https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8
  (the repository still contains the earlier Dec 10 cutoff).
