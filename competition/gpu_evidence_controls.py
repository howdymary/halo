"""Portable fixed controls for the owned GPU-evidence test set."""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from competition import gpu_evidence_baselines as baselines
from competition import gpu_grounding_data as data
from competition.gpu_grounding_eval import evaluate_predictions
from competition.gpu_grounding_registered_run import retained_predictions

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).with_name('assets') / 'gpu_evidence_controls'
CONTROLS = (
    ('rules', baselines.predict_rules),
    ('always_abstain', baselines.predict_always_abstain),
    ('answer_all', baselines.predict_answer_all),
)


def outside_checkout(path):
    resolved = Path(path).expanduser().resolve()
    if resolved == ROOT or resolved.is_relative_to(ROOT):
        raise ValueError('Outputs and caches must be outside the checkout')
    return resolved


def write_json(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_release():
    release = json.loads((ASSETS / 'release.json').read_text())
    if release.get('schema_version') != 'gpu-evidence-controls-release-v1' or release['dataset_seed'] != 17:
        raise ValueError('Use the fixed controlled-v2 seed17 release')
    for name, expected in release['source_sha256'].items():
        if baselines.sha(ROOT / name) != expected:
            raise ValueError('Measured parser, generator, native runtime or scorer changed: ' + name)
    for name, expected in release['asset_sha256'].items():
        if baselines.sha(ASSETS / name) != expected:
            raise ValueError('Fixed training demonstration or configuration changed: ' + name)
    return release


def verify_dataset(directory, release):
    if baselines.sha(directory / 'manifest.json') != release['dataset_manifest_sha256']:
        raise ValueError('Rebuilt dataset manifest differs from the measured export')
    for name, expected in release['dataset_files'].items():
        if baselines.sha(directory / name) != expected:
            raise ValueError('Rebuilt dataset file differs from the measured export: ' + name)


def append_demonstrations(rows, suffix):
    if '<|' in suffix:
        raise ValueError('Training demonstrations must contain ordinary text only')
    transformed = []
    for original in rows:
        if original.get('split') != 'test' or len(original['messages']) != 2:
            raise ValueError('Expected a prompt-only test row with two messages')
        row = copy.deepcopy(original)
        if row['messages'][0]['role'] != 'system' or row['messages'][-1]['role'] != 'user':
            raise ValueError('Expected a system instruction and final user packet')
        row['messages'][0]['content'] += suffix
        transformed.append(row)
    return transformed


def prepare(directory):
    release = load_release()
    output = outside_checkout(directory)
    if output.exists():
        raise ValueError('Choose a fresh output directory; controls never overwrite or resume')
    output.mkdir(parents=True)
    dataset = output / 'dataset'
    data.write_dataset(dataset, seed=17)
    verify_dataset(dataset, release)
    training = {row['presentation_id']: row for row in baselines.load_jsonl(dataset / 'train.jsonl')}
    demos = baselines.load_jsonl(ASSETS / 'training-demonstrations.jsonl')
    if len(demos) != 2 or any(row.get('split') != 'train' or training.get(row['presentation_id']) != row for row in demos):
        raise ValueError('Fixed demonstrations must be exact members of the rebuilt training split')
    original = baselines.load_jsonl(dataset / 'test.prompts.jsonl')
    if len(original) != 480 or {row['case_id'] for row in demos} & {row['case_id'] for row in original}:
        raise ValueError('Expected all480 held-out presentations without training-demo overlap')
    transformed = append_demonstrations(original, (ASSETS / 'demonstration-system-suffix.txt').read_text())
    baselines.write_jsonl(output / 'fewshot.test.prompts.jsonl', transformed)
    for name, predict in CONTROLS:
        baselines.write_jsonl(output / f'{name}.predictions.jsonl', baselines.control_predictions(original, predict))
    for name, expected in release['outputs_sha256'].items():
        if baselines.sha(output / name) != expected:
            raise ValueError('Prepared control bytes differ from the measured comparator: ' + name)
    model_inputs = output / 'model-inputs'
    model_inputs.mkdir()
    shutil.copyfile(output / 'fewshot.test.prompts.jsonl', model_inputs / 'test.prompts.jsonl')
    receipt = {'schema_version': 'gpu-evidence-controls-preparation-v1', 'presentations': 480,
               'dataset_manifest_sha256': release['dataset_manifest_sha256'],
               'release_sha256': baselines.sha(ASSETS / 'release.json'),
               'outputs_sha256': release['outputs_sha256'], 'training_demo_reselection': False,
               'prediction_input_boundary': 'Rendered messages only; no case or gold metadata passed to rules.',
               'model_input_directory_contains_only': ['test.prompts.jsonl'],
               'model_generations': 0, 'tokenizer_downloads': 0}
    write_json(output / 'controls-preparation.json', receipt)
    return receipt


def verify_prepared(directory, release):
    prepared = outside_checkout(directory)
    receipt = json.loads((prepared / 'controls-preparation.json').read_text())
    if receipt['release_sha256'] != baselines.sha(ASSETS / 'release.json'):
        raise ValueError('Preparation belongs to another control release')
    verify_dataset(prepared / 'dataset', release)
    for name, expected in release['outputs_sha256'].items():
        if baselines.sha(prepared / name) != expected:
            raise ValueError('Prepared control bytes changed: ' + name)
    if (sorted(path.name for path in (prepared / 'model-inputs').iterdir()) != ['test.prompts.jsonl']
            or baselines.sha(prepared / 'model-inputs/test.prompts.jsonl') != release['outputs_sha256']['fewshot.test.prompts.jsonl']):
        raise ValueError('Model inputs must contain only the unchanged prompt-only480 rows')
    return prepared


def score(directory, output_dir, two_shot_predictions=None):
    release = load_release()
    prepared = verify_prepared(directory, release)
    output = outside_checkout(output_dir)
    if output.exists():
        raise ValueError('Choose fresh scored-output paths; retained metrics are never overwritten')
    gold = baselines.load_jsonl(prepared / 'dataset/test.gold.jsonl')
    paths = {name: prepared / f'{name}.predictions.jsonl' for name, _ in CONTROLS}
    if two_shot_predictions is not None:
        paths['two_shot_base'] = Path(two_shot_predictions).expanduser().resolve()
    output.mkdir(parents=True)
    reports = {}
    for name, path in paths.items():
        predictions, malformed = retained_predictions(path)
        metrics = evaluate_predictions(gold, predictions)
        metrics['malformed_prediction_line_numbers'] = malformed
        metrics['scope'] = release['scope']
        metrics['predictions_sha256'] = baselines.sha(path) if path.is_file() else None
        write_json(output / f'{name}.metrics.json', metrics)
        reports[name] = {'balanced_grounded_success': metrics['balanced_grounded_success'],
                         'expected_presentations': metrics['expected_presentations'],
                         'missing_predictions': metrics['missing_predictions'],
                         'metrics_sha256': baselines.sha(output / f'{name}.metrics.json')}
    result = {'schema_version': 'gpu-evidence-controls-score-v1', 'reports': reports,
              'scope': release['scope'], 'all_expected_presentations_retained': True,
              'model_generations': 0, 'primary_statistical_comparison_changed': False}
    write_json(output / 'controls-scores.json', result)
    return result


def generate(directory, output_dir, cache_dir):
    release = load_release()
    prepared = verify_prepared(directory, release)
    output, cache = outside_checkout(output_dir), outside_checkout(cache_dir)
    if output.exists():
        raise ValueError('Choose fresh generation paths; never retry or resume a measured pass')
    output.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, 'HF_HOME': str(cache), 'HF_HUB_CACHE': str(cache / 'hub'),
                   'HUGGINGFACE_HUB_CACHE': str(cache / 'hub'), 'TRANSFORMERS_CACHE': str(cache / 'hub'),
                   'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'TOKENIZERS_PARALLELISM': 'false', 'WANDB_DISABLED': 'true'}
    common = {'role': 'base', 'seed': 17, 'config': str(ASSETS / 'native-base-config.yaml'),
              'cache': str(cache), 'dataset': str(prepared / 'model-inputs'), 'expected_split': 'test',
              'expected_rows': 480, 'prompt_filename': 'test.prompts.jsonl', 'stage_wall_seconds': 3150,
              'expected_prompts_sha256': release['outputs_sha256']['fewshot.test.prompts.jsonl'],
              'expected_template_sha256': release['template_sha256']}
    completion = {'status': 'failed', 'scope': release['scope'], 'model_inference_requested': True,
                  'native_generation': 'Unchanged competition.gpu_grounding_native_eval.generate_rows via the public native worker.',
                  'policy': release['policy'], 'anonymous_cache_aliases': {key: environment[key] for key in (
                      'HF_HOME', 'HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE')}}
    for phase, prepare_only, seconds in [('download', True, 1200), ('generate', False, 3300)]:
        request = {**common, 'prepare_only': prepare_only,
                   'output': str(output / ('prepared-base' if prepare_only else 'native-base'))}
        request_path = output / f'{phase}-request.json'
        write_json(request_path, request)
        with (output / f'{phase}.log').open('x') as log:
            try:
                process = subprocess.run([sys.executable, '-m', 'competition.gpu_evidence_reproduce_worker',
                                          '--request', str(request_path)], cwd=ROOT, env=environment,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=seconds, check=False)
                returncode = process.returncode
            except subprocess.TimeoutExpired:
                returncode = 124
        if returncode:
            completion.update(failed_phase=phase, returncode=returncode)
            if prepare_only:
                completion['model_responses_generated'] = 0
            write_json(output / 'completion.json', completion)
            return completion
    if not (output / 'native-base/predictions.jsonl').is_file() or not (output / 'native-base/summary.json').is_file():
        raise RuntimeError('Native worker returned without retained predictions and summary')
    completion.update(status='completed', predictions_path=str(output / 'native-base/predictions.jsonl'))
    write_json(output / 'completion.json', completion)
    return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'generate', 'score'))
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--two-shot-predictions', type=Path)
    args = parser.parse_args()
    if args.phase != 'prepare' and args.output_dir is None:
        parser.error('--output-dir is required for generate and score')
    if args.phase == 'generate' and args.cache_dir is None:
        parser.error('--cache-dir is required for generate')
    if args.phase == 'prepare':
        result = prepare(args.directory)
    elif args.phase == 'generate':
        result = generate(args.directory, args.output_dir, args.cache_dir)
    else:
        result = score(args.directory, args.output_dir, args.two_shot_predictions)
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if result.get('status') == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
