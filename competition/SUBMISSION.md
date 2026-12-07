# Evidence-grounded GPU rental forecasting and social posts

## Track

- Track: ft-hf; model: Qwen/Qwen3.5-4B
- Best-use tracks: Modal and Firecrawl
- Team lead: @howdymary (solo)
- Final public-fork branch: work (public fork pending)

## Method and status

The project tests whether sourced social and news evidence improves seven-day
GPU rental forecasts, and whether Halo post-training adds value beyond the same
evidence given to the base model. The planned comparison crosses base/trained
models with price-only/social inputs. Both social arms receive the same frozen
evidence packet; both training arms receive matched forecast supervision.

The implemented coverage audit separates advertised rates, capacity claims,
announcements, and transactions. It checks exact contract identity, retained
body hashes, supporting quotes, historical archive proof, actual observation
times, and reuse rights. Backfilled files and newly retrieved posts cannot
silently become historical features. The original protected outcome panels
remain outside this study.

The independent prospective pipeline retains daily price and news captures,
supports bounded X API ingestion, locks protocols before origins, and records
exact feature packets and forecasts before deadlines. Labels settle from the
first qualifying target-window capture after the target day ends. Persistence,
empirical intervals, and a ridge quantile reference establish operational
comparisons. The operational pilot permits no confirmatory claim; the longer
factorial requires qualified data, frozen model artifacts, and a development
power assessment before registration.

The earlier H100 smoke adapter is saved. Its single development comparison did
not improve seven-day pinball. No new social-signal or post-training gain is
reported. See `GPU_PROJECT_PLAN.md` for the current research sequence and
`GPU_SOCIAL_FORECAST_PLAN.md` for the implemented forecast contract.

## Reproduction and reused work

`modal run competition/modal_gpu_social_audit.py` audits private retained inputs
inside the required Halo image. `modal_gpu_social_study.py` runs the independent
pipeline. Public model, dataset, evaluation, and final rerun artifacts remain
pending; these commands are development tooling.

The work reuses Halo, Qwen3.5-4B, the pinned `howdymary/mochi-demo` forecasting
project, Tinker cookbook serialization, Pacific Machines gpu-price-pack,
Hubbard GPU Price Tracker, and GPU Rental Prices. Source hashes and attribution
remain with private data. Native assistant-span SFT differs from Tinker's
candidate CE. Source rights and historical coverage still limit training.

## Platforms used

Modal runs validation, private source storage, coverage processing, CPU forecast
collection, and the earlier H100 smoke training. Retained source volumes are
read-only. Firecrawl supplies X API records, archived source bodies, and prior
web captures. Baseten and White Circle have credit setup recorded but no
substantive project experiment yet. The synthetic trial is in `competition/trial`.

## Acknowledgment

- @howdymary accepted the rules on 2026-12-05, confirmed acceptance, read the
  Terms and competition README, and confirmed solo participation.
- The App is installed only on the selected private repository and copies
  pushed branches about every 30 minutes without a reply.
- Final code, model, data, and writeup must be public. Current organizer guides
  and upstream competition tip set Dec 13, 2026, 11:59 PM Pacific:
  https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8
