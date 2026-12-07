#!/usr/bin/env bash
# Rebuild the owned data and train the selected recipe in the official Halo image.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo 'Usage: bash competition/run_gpu_evidence_training.sh NEW_OUTPUT_DIRECTORY 17|29|43 [--prepare-only]' >&2
  exit 2
fi
case "$2" in 17|29|43) ;; *) echo 'Use a registered optimizer seed: 17, 29 or 43.' >&2; exit 2 ;; esac
if [[ $# -eq 3 && "$3" != '--prepare-only' ]]; then
  echo 'The only optional argument is --prepare-only.' >&2
  exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$repo_dir"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
run_dir="$(python - "$1" "$repo_dir" <<'PY'
import sys
from pathlib import Path

root, repo = Path(sys.argv[1]).expanduser().resolve(), Path(sys.argv[2]).resolve()
if root == repo or root.is_relative_to(repo) or root.exists():
    raise SystemExit('Use a new output directory outside the checkout; no overwrite or resume.')
root.mkdir(parents=True)
print(root)
PY
)"
export HF_HOME="$run_dir/cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TMPDIR="$run_dir/tmp"
export HALO_DATA_ROOT="$run_dir"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
mkdir -p -- "$TMPDIR"

python - "$run_dir" "$2" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import yaml

from competition.gpu_grounding_data import write_dataset
from competition.gpu_grounding_runtime import _audit

root, seed = Path(sys.argv[1]), int(sys.argv[2])
manifest = write_dataset(root / 'dataset', 17)
train = root / 'dataset/train.jsonl'
expected = '1467f4b01e183d8a9abcdf0a89d0c42f69223de115a0a2706b65f6b9ef555876'
actual = hashlib.sha256(train.read_bytes()).hexdigest()
if actual != expected or manifest['split_counts']['train']['presentations'] != 720:
    raise ValueError('Training bytes differ from the frozen720-row dataset.')
recipe_path = Path('competition/gpu_grounding_gptoss_candidate_a.yaml')
recipe_sha = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
if recipe_sha != '8d0a5e4b82b54f07dc9090808f07c036977c86457c585b9c9ec799c2b4e128a6':
    raise ValueError('The selected candidate-A source recipe changed.')
recipe = yaml.safe_load(recipe_path.read_text())
recipe.update(
    model_revision='6cee5e81ee83917806bbde320786a8fb61efebee',
    dataset=str(train), seed=seed, data_seed=seed, output_dir=str(root / 'adapter'),
)
resolved = root / 'resolved.yaml'
resolved.write_text(yaml.safe_dump(recipe, sort_keys=False))
rows = [json.loads(line) for line in train.read_text().splitlines()]
audit = _audit(recipe, rows, root)
if audit['template_sha256'] != 'fb04b41e446fc09e2dc9b11809f54884740acbed36aa98258a820c6f2b55b7dc':
    raise ValueError('The native training template changed.')
receipt = {
    'schema_version': 'gpu-evidence-portable-training-v1',
    'dataset_seed': 17, 'optimizer_seed': seed, 'rows': len(rows),
    'train_sha256': actual,
    'recipe_source_sha256': recipe_sha,
    'resolved_config_sha256': hashlib.sha256(resolved.read_bytes()).hexdigest(),
    'template_sha256': audit['template_sha256'],
    'audit_rows': audit['rows_checked'],
    'full_rows_fit_without_truncation': audit['full_rows_fit_without_truncation'],
    'all_prompt_tokens_excluded_from_supervision': audit['all_prompt_tokens_excluded_from_supervision'],
    'training_entrypoint': 'scripts/training/sft.py',
    'model_revision': recipe['model_revision'],
    'report_to': recipe['report_to'],
    'training_completed': False,
}
(root / 'preparation.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
PY

if [[ "${3:-}" == '--prepare-only' ]]; then
  exit 0
fi
python - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

from competition.gpu_evidence_reproduce_worker import saved_resource_preflight

root = Path(sys.argv[1])
path = saved_resource_preflight(root / 'cache', root / 'training')
facts = json.loads(path.read_text())
problems = []
if facts['cache_free_bytes'] < 120 * 1024**3:
    problems.append('training_requires120GiB_free_disk')
if facts['effective_available_ram_bytes'] < 90 * 1024**3:
    problems.append('training_requires90GiB_effective_available_RAM')
if facts['cuda_free_bytes'] < 90 * 1024**3:
    problems.append('training_requires90GiB_free_GPU_memory')
result = {'base_preflight': str(path), 'training_additional_problems': problems}
(root / 'training-capacity.json').write_text(json.dumps(result, indent=2) + '\n')
if problems:
    raise RuntimeError('Training capacity check failed: ' + ', '.join(problems))
PY
python scripts/training/sft.py "$run_dir/resolved.yaml"
python - "$run_dir" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoints = sorted((root / 'adapter').glob('checkpoint-*'))
if len(checkpoints) != 1:
    raise ValueError('Expected exactly one complete epoch checkpoint.')
checkpoint = checkpoints[0]
state = json.loads((checkpoint / 'trainer_state.json').read_text())
if state['global_step'] != 90 or state['max_steps'] != 90:
    raise ValueError('The full selected720-row single-epoch schedule did not complete.')
result = {
    'schema_version': 'gpu-evidence-portable-training-result-v1',
    'status': 'completed', 'optimizer_steps': state['global_step'],
    'adapter': str(checkpoint),
    'adapter_weight_sha256': hashlib.sha256((checkpoint / 'adapter_model.safetensors').read_bytes()).hexdigest(),
    'adapter_config_sha256': hashlib.sha256((checkpoint / 'adapter_config.json').read_bytes()).hexdigest(),
    'preparation_sha256': hashlib.sha256((root / 'preparation.json').read_bytes()).hexdigest(),
    'scope': 'Training reproduction only; no additional held-out evaluation or model selection.',
}
(root / 'training-result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
PY
