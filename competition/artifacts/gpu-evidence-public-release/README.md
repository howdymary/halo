# Public artifact verification

Anonymous byte and repository-metadata checks passed for five Hugging Face repositories: three model bundles, the owned dataset and the static writeup Space. All **51 payload files (143,099,241 bytes)** match expected release hashes. Five automatic `.gitattributes` files appear in the trees and are excluded from these totals.

[verification.json](verification.json) records every immutable revision, public source URL, payload size, SHA-256 and retrieval time. It also records component-license metadata and the nine downloaded JSONL row counts. No weights, corpus bodies, private operational files or raw X/news sources are copied into this directory.

| Artifact | Immutable revision | Files |
| --- | --- | ---: |
| [seed17](https://huggingface.co/mliuuu/gpt-oss-20b-gpu-evidence-seed17/tree/43afa19d5f832552af71e858d406b5fbeb2685d5) | `43afa19d5f832552af71e858d406b5fbeb2685d5` | 11 |
| [seed29](https://huggingface.co/mliuuu/gpt-oss-20b-gpu-evidence-seed29/tree/2073ab2f25c6106392f82586fe294dee1afba6d3) | `2073ab2f25c6106392f82586fe294dee1afba6d3` | 11 |
| [seed43](https://huggingface.co/mliuuu/gpt-oss-20b-gpu-evidence-seed43/tree/dcd6975b2b53fe8dc0ad50ef65d3a0abc1b71777) | `dcd6975b2b53fe8dc0ad50ef65d3a0abc1b71777` | 11 |
| [dataset](https://huggingface.co/datasets/mliuuu/gpu-evidence-grounding-v2/tree/f791bc9274452a97abf5f68cc6dfc980e561ff95) | `f791bc9274452a97abf5f68cc6dfc980e561ff95` | 12 |
| [space](https://huggingface.co/spaces/mliuuu/gpu-evidence-study/tree/75c644893e425ce1b8a114751f04fa4b169e9558) | `75c644893e425ce1b8a114751f04fa4b169e9558` | 6 |

[hosting-observations.json](hosting-observations.json) separately records live Space HTML and two PNG HTTP-200 checks. The images match exactly; hosting adds content to the HTML, so served HTML is not an immutable source-byte proof. The final Space tree contains only six payload files and automatic attributes. The earlier unused generated stylesheet and direct-only 302 transport observations are disclosed.

At December 8, 2026, 06:33:25 UTC, official dataset-processing metadata reported `sft/train` ready with 720 rows and seven columns; four configurations were pending and none had failed. This dated metadata observation is not a visual viewer check or an immutable runtime guarantee.

Full anonymous cold-inference replay and public tokenizer instantiation were not performed. Publication checks establish no additional scientific replicate or GPU price-forecasting result. This directory makes no assertion about GitHub App verification or final submission completion.
