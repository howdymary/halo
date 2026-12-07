# Reproduce the selected GPU evidence training recipe

Run this command inside the official Halo Hopper image on one H200, from a
clean checkout:

```bash
bash competition/run_gpu_evidence_training.sh /scratch/gpu-evidence-train17 17
```

Use a new output directory outside the checkout. Optimizer seeds 17, 29 and 43
are supported; the dataset seed stays 17. The command installs nothing,
downloads the pinned public GPT-OSS base without implicit authentication,
disables remote experiment logging and puts its data, cache and outputs in
that directory. Process-control temporary files use a separate short local
`/tmp/halo-ev.XXXXXXXX` directory; it is not a symlink into persistent storage.
The exact image is
`public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`.

The script rebuilds the owned fictional dataset and verifies the training
file's SHA256 before training. It resolves candidate A with model revision
`6cee5e81ee83917806bbde320786a8fb61efebee`, audits all 720 native completion
masks, then runs the existing `scripts/training/sft.py` entry point. The selected
one-epoch LoRA recipe uses rank16/alpha32 attention adapters, learning rate
0.0001, batch size1 and gradient accumulation8, for90 optimizer updates.
GPT-OSS retains live frozen sinks, eager attention and the original final-channel
template. No packing or reasoning targets are introduced.

Before downloading training weights, the command saves actual disk/RAM/GPU
capacity and ECC health. It requires one healthy H200, 120GiB free cache space,
90GiB effective available host RAM and at least90GiB free GPU memory. The
CPU-only preparation path does not run that GPU preflight.

Before preparation or model-weight downloads, a separate IPC preflight performs
an actual `multiprocess.Manager` proxy roundtrip and a local Unix-socket
request/response. `process-temp-preflight.json` records the short directory,
actual Manager socket address, persistent cache paths and outcome. The explicit
HF hub aliases and `HF_DATASETS_CACHE` remain under the persistent output
directory. Dataset workers still use the unchanged `num_proc=2` recipe. Long
persistent output paths therefore do not become Unix-socket names.

`preparation.json` records hashes and the mask audit before optimizer work.
`training-result.json` exists only after the complete90-step checkpoint has
been verified; it records the actual weight/config hashes. Logs and checkpoint
files remain in the output directory. A failed process remains a failed attempt;
the command refuses an existing output directory rather than silently resuming.

On a normal or catchable failing exit, the command copies remaining regular
local temporary files into `process-temp-archive/files/` and records lstat
metadata in `process-temp-archive.json`. Symlink targets and socket/special-file
metadata are recorded without following symlinks or copying Unix sockets. It
does not explicitly delete local or persistent paths. Transient IPC sockets are
not promised persistent contents; kernel termination can prevent an exit trap.
The archive receipt preserves the original command exit code. A training
failure retains that code even if archival also fails; archival failure after
an otherwise successful command returns nonzero and is visible on stderr.

For a CPU-only preparation and mask audit inside the same image:

```bash
bash competition/run_gpu_evidence_training.sh /scratch/gpu-evidence-prepare17 17 --prepare-only
```

The preparation path passed the official-image check, including rejection of
an output inside the checkout, an existing output and an unregistered seed.
Its resolved configuration equals the frozen candidate A apart from data/output
relocation. An initial cold command failed before optimizer updates because its
old long persistent `TMPDIR` exceeded the AF_UNIX path limit. That attempt and
its cache remain retained. The short-local-IPC correction passed the targeted
official-image CPU regression and one fresh cold H200 delivery: all 720 masks,
90 seed-17 updates and weight/configuration bytes identical to canonical seed17.
The full host command took 345.850 seconds; its subprocess took 303.994 seconds.
This measured delivery adds no held-out response or independent scientific
replicate and does not guarantee another machine's runtime.

This command reproduces training, without opening held-out gold for evaluation
or adding another independent experimental repeat. Use
`competition.gpu_evidence_reproduce` for fresh native base/adapter evaluation
with `--release-protocol competition/assets/gpu_evidence_release.json`. The
protocol binds the exact artifacts; public model/data revisions and anonymous
file/hash/metadata checks remain pending approved publication. Full anonymous
cold-inference replay remains an unperformed limitation; no further model job is
planned or reserved.

The corpus contains no real X/news body, real provider quote or historical
price label. The learning result concerns controlled GPU evidence grounding
and abstention. Natural-source reliability and seven-day forecasting require
their separate evaluations.
