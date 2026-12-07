# Reproduce the controlled comparators

Run these commands from the repository root in the official Hopper Halo image.
All output and cache paths must resolve outside the checkout. The commands install
nothing, upload nothing and require no API token.

```bash
python -m competition.gpu_evidence_controls prepare --directory /scratch/controls
python -m competition.gpu_evidence_controls score --directory /scratch/controls --output-dir /scratch/control-scores
```

Preparation rebuilds the exact owned seed17 controlled-v2 dataset and verifies its
manifest and split hashes. It copies the two fixed training demonstrations into
ordinary system text, preserving every current user packet. The 480 two-shot
prompts and three deterministic prediction files must match the measured hashes.
The original rules parser is preserved byte for byte in `gpu_evidence_baselines.py`.
No model is loaded during preparation or scoring.

An optional full two-shot base pass uses one H200 and the unchanged native Halo
loader, renderer and `generate_rows` path. Its saved capacity/ECC preflight runs
before anonymous public downloads. All four Hugging Face cache aliases point to
the supplied external cache. The model revision, original configuration and native
chat-template hash are fixed; generation remains greedy with 4096 input tokens,
2048 generated tokens, 120 seconds per request and 3150 seconds for the native pass.
Model inputs contain only the 480 prompt rows; test gold stays in the scoring path.

```bash
python -m competition.gpu_evidence_controls generate --directory /scratch/controls --output-dir /scratch/two-shot --cache-dir /scratch/hf-cache
python -m competition.gpu_evidence_controls score --directory /scratch/controls --output-dir /scratch/full-control-scores --two-shot-predictions /scratch/two-shot/native-base/predictions.jsonl
```

Scoring uses the frozen v3 policy and every expected presentation, including
missing, malformed or truncated responses. Passing an already retained two-shot
prediction file to `score` needs no GPU. These separately measured comparators are
not additional primary seed pairs. The rules control understands the owned source
and question grammar; its performance does not establish natural news extraction,
popularity-bias mitigation or GPU forecasting ability.
