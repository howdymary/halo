# Evidence-backed bug report extraction

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use track: Modal
- Team lead: @howdymary (solo)
- Branch of the public fork for the final code: work (public fork pending)

## What changed and why

Use Halo LoRA SFT to extract affected version, last working version, platform,
and error message from bug reports. Every value must include an exact supporting
quote; absent facts must produce null. Establish the base-model evaluation before
task training, with separate training and evaluation record/template families.

## Result and reproduction

No task-quality result has been measured. Initial training pipeline check pending.
Final training and evaluation commands will be recorded after validation.
The dataset generator, scorer, and base/adapter evaluation command are implemented.
Starter validation passed; its log is in `competition/artifacts/starter-validation.log`.

## What it builds on

Halo and Qwen/Qwen3-4B-Instruct-2507. Initial pipeline check uses the shipped
UltraChat LoRA recipe; task data will be generated from structured records.

## Platforms used

Modal runs the Halo validation and the bounded single-H100 training check, with
datasets, model cache, and logs on a persistent Volume.

## Limits

No claim of quality improvement or practical generalization yet. Final public
model, datasets, writeup, and submission remain pending.

## Acknowledgment

- Rules read and accepted by: @howdymary, 2026-12-05.
- Participant confirmed acceptance, Terms and competition README read, App
  installed only on the selected private repository, and its branch-copying
  behavior (about every 30 minutes, without a reply).
- Participant confirmed solo participation and public final code/model/data/writeup.
- Current organizer guides extend the cutoff to Dec 13, 2026, 11:59 PM Pacific:
  https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8
  (the repository still contains the earlier Dec 10 cutoff).
