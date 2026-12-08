# GPU rental fact grounding with GPT-OSS

Track: ft-gpt-oss · Model: openai/gpt-oss-20b · GPU: H200
Partner tracks: Modal, Firecrawl · Team lead: @howdymary, solo
Public fork: [howdymary/halo, branch work](https://github.com/howdymary/halo/tree/work)
[Writeup](https://huggingface.co/spaces/mliuuu/gpu-evidence-study) · [X post](https://x.com/howdymary/status/2130191717928419729)

Halo LoRA SFT improves supported GPU rental fact extraction, literal evidence
quotes and abstention. Fictional fact families are split between training,
development and test; question and source grammars are shared. Recipe A was
selected on development before final testing.

Across three registered seed pairs, family-balanced grounded success increased
from 0.7791666666666667 to 0.9583333333333334. The paired family-bootstrap
interval for the difference is [0.11456597222222223, 0.24376736111111086],
conditional on the fixed checkpoints. Invalid, missing and truncated outputs
fail. All seed points, family effects, regressions and failed attempts are retained.

The grammar-specific rules parser scores 1.0. The separate new-format/fact
transfer interval spans zero. SFT uses more tokens and wall time, with literal
citation regressions for some checkpoints. Natural X/news reliability,
popularity robustness and seven-day forecasting improvement remain unestablished.
Prospective price monitoring is deployed; its outcomes are not mature.

The exact three-adapter evaluation is `run.command`, also
`finetune.eval_command`, in [submission.yaml](submission.yaml). It uses the
pinned public artifacts, frozen protocol and a new persistent-scratch output.
The clean six-pass replay reproduced all original scores and the interval in
128 reported minutes, with warm base weights and local adapters. The official
manifest exempts model evaluation from the generic 30-minute budget.
Anonymous cold inference remains unperformed. Corrected fresh-cache training
completed 720 rows and 90 updates, reproducing original seed-17 weights/config;
the initial pre-update IPC failure remains retained.

All three original adapters and the owned dataset are public at immutable
revisions. [Anonymous verification](artifacts/gpu-evidence-public-release/README.md)
matched all 51 declared model/dataset/Space files. The report and figures render;
hosted dataset processing is partial. Public-fork App authorization still awaits
GitHub's security check, and final_review remains false.

Platforms used: Modal ran Halo training, evaluation, validation, retained
artifacts and bounded source monitoring. Firecrawl retrieved X API records,
archived bodies and web sources. Retrieval grants no reuse rights. Tinker
supplied a separate Iterate-funded development screen. Baseten and White Circle
activation alone is not claimed as substantive use.

Reused work includes Halo, pinned GPT-OSS and Inkling-2-Mini, earlier Qwen
engineering, Tinker cookbook serialization, mochi-demo, Pacific Machines
gpu-price-pack, Hubbard GPU Price Tracker and GPU Rental Prices.
`builds_on` records versions and attribution; [GPU_PROJECT_PLAN.md](GPU_PROJECT_PLAN.md)
records the complete method and remaining research.

## Acknowledgment

@howdymary confirmed acceptance, the Terms/README and solo participation on
2026-12-05. The App currently has only the private repository; public-fork access
awaits GitHub's security check. It copies pushed branches about every 30 minutes
without a reply. Final artifacts must be public before the extended December 13,
2026, 11:59 PM Pacific cutoff. Publication and final review are authorized.
