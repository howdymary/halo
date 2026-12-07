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
# Process-control sockets need a short local path, independent of persistent mounts.
process_temp_dir="$(mktemp -d /tmp/halo-ev.XXXXXXXX)"
export TMPDIR="$process_temp_dir"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export HALO_DATA_ROOT="$run_dir"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true

archive_process_temp() {
  local command_status="$1"
  trap - EXIT
  set +e
  python - "$run_dir" "$TMPDIR" "$command_status" <<'PY'
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

root, local, command_status = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
archive = root / 'process-temp-archive'
receipt = {
    'schema_version': 'gpu-evidence-process-temp-archive-v1',
    'original_command_exit_code': command_status,
    'local_process_control_temp': str(local),
    'strategy': 'Copy regular files; retain lstat/symlink metadata; never follow symlinks or copy sockets.',
    'explicit_deletions': False,
    'transient_socket_persistence_promised': False,
    'entries': [],
}

def retain(directory_fd, relative=Path()):
    for name in sorted(os.listdir(directory_fd)):
        path = relative / name
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        item = {
            'path': str(path), 'mode': info.st_mode, 'size': info.st_size,
            'mtime_ns': info.st_mtime_ns, 'uid': info.st_uid, 'gid': info.st_gid,
        }
        receipt['entries'].append(item)
        if stat.S_ISDIR(info.st_mode):
            item['kind'] = 'directory'
            child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd)
            try:
                retain(child_fd, path)
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(info.st_mode):
            item['kind'] = 'regular'
            destination = archive / 'files' / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            source_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
            digest = hashlib.sha256()
            with os.fdopen(source_fd, 'rb') as source, destination.open('xb') as target:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise RuntimeError('Temporary file changed type during archival')
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    target.write(chunk)
                    digest.update(chunk)
            os.chmod(destination, stat.S_IMODE(info.st_mode))
            os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns), follow_symlinks=False)
            item.update(copied=True, sha256=digest.hexdigest())
        elif stat.S_ISLNK(info.st_mode):
            item.update(kind='symlink', target=os.readlink(name, dir_fd=directory_fd), copied=False)
        elif stat.S_ISSOCK(info.st_mode):
            item.update(kind='socket', copied=False, reason='Transient process-control endpoint; metadata only.')
        else:
            item.update(kind='other_special', copied=False, reason='Metadata only; never open special files.')

try:
    if (
        not local.is_absolute() or local.is_symlink() or local != local.resolve()
        or local.parent != Path('/tmp').resolve() or not local.name.startswith('halo-ev.')
        or len(os.fsencode(local)) > 40
    ):
        raise RuntimeError('Refuse to archive any path except the owned real short local /tmp/halo-ev.* directory')
    local_info = os.lstat(local)
    if not stat.S_ISDIR(local_info.st_mode) or local_info.st_uid != os.getuid():
        raise RuntimeError('Process-control temporary directory is not an owned real directory')
    archive.mkdir()
    local_fd = os.open(local, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        retain(local_fd)
    finally:
        os.close(local_fd)
    receipt['status'] = 'completed'
except Exception as error:
    receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
    raise
finally:
    (root / 'process-temp-archive.json').write_text(json.dumps(receipt, indent=2) + '\n')
PY
  local archive_status="$?"
  if [[ "$archive_status" -ne 0 ]]; then
    echo "Process-temp archival failed (archive=$archive_status, original command=$command_status)." >&2
  fi
  if [[ "$command_status" -ne 0 ]]; then
    exit "$command_status"
  fi
  exit "$archive_status"
}
trap 'archive_process_temp "$?"' EXIT

python - "$run_dir" <<'PY'
import json
import os
import socket
import stat
import sys
from pathlib import Path

from multiprocess import Manager

root, local = Path(sys.argv[1]), Path(os.environ['TMPDIR'])
receipt = {
    'schema_version': 'gpu-evidence-short-local-ipc-preflight-v1',
    'strategy': 'Unique real short local /tmp directory for process control; persistent explicit Hugging Face caches.',
    'local_process_control_temp': str(local),
    'local_realpath': str(local.resolve()),
    'local_is_symlink': local.is_symlink(),
    'local_path_bytes': len(os.fsencode(local)),
    'persistent_run_directory': str(root),
    'persistent_run_directory_bytes': len(os.fsencode(root)),
    'persistent_cache_paths': {key: os.environ[key] for key in (
        'HF_HOME', 'HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE', 'HF_DATASETS_CACHE')},
    'manager_transport': 'AF_UNIX',
    'before_dataset_preparation_and_model_weights': True,
}
try:
    if local.is_symlink() or local.resolve().parent != Path('/tmp').resolve() or len(os.fsencode(local)) > 40:
        raise RuntimeError('Process-control temporary directory must be a real short local /tmp directory')
    with Manager() as manager:
        shared = manager.dict()
        shared['roundtrip'] = 'halo-ipc-ok'
        if shared['roundtrip'] != 'halo-ipc-ok':
            raise RuntimeError('Manager proxy roundtrip failed')
        address = manager.address
        if not isinstance(address, str) or not stat.S_ISSOCK(os.lstat(address).st_mode):
            raise RuntimeError('Manager did not establish its actual local AF_UNIX socket')
        receipt.update(manager_address=address, manager_address_bytes=len(os.fsencode(address)), manager_roundtrip=True)
    address = local / 'preflight.sock'
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(address))
        server.listen(1)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(address))
            with server.accept()[0] as peer:
                client.sendall(b'halo-ipc-probe')
                if peer.recv(64) != b'halo-ipc-probe':
                    raise RuntimeError('AF_UNIX request roundtrip failed')
                peer.sendall(b'halo-ipc-ok')
                if client.recv(64) != b'halo-ipc-ok':
                    raise RuntimeError('AF_UNIX response roundtrip failed')
    receipt.update(status='passed', explicit_socket_roundtrip=True)
except Exception as error:
    receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
    raise
finally:
    (root / 'process-temp-preflight.json').write_text(json.dumps(receipt, indent=2) + '\n')
PY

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
