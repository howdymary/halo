"""Rebuild the archived posthoc flag decomposition without inference or statistical tests."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_OUTPUT_SHA256 = '122de6c3a0df74493612b6b5b2fbbea9d0540cc0538dffba6b67339270c3756f'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def decompose(paths):
    decomposed, deltas = [], []
    for seed in [17, 29, 43]:
        role_rows = {}
        for role in ['base', 'sft']:
            report_path = Path(paths[f'{role}{seed}'])
            report = read(report_path)
            if report['n'] != 480 or len(report['rows']) != 480 or report['missing_predictions'] != 0:
                raise ValueError('Posthoc decomposition must retain all480 rows')
            if report['run_identity']['seed'] != seed or report['run_identity']['role'] != role:
                raise ValueError('Role/seed mismatch')
            facts, primary = 0, 0
            for row in report['rows']:
                for key in ['schema_valid', 'decision_correct', 'value_correct', 'success']:
                    if type(row[key]) is not bool:
                        raise ValueError('Expected retained boolean flags')
                factual = row['schema_valid'] and row['decision_correct'] and row['value_correct']
                if row['success'] and not factual:
                    raise ValueError('Primary success must imply the non-proof component flags')
                facts += int(factual)
                primary += int(row['success'])
            entry = {'seed': seed, 'role': role, 'denominator': 480,
                     'schema_decision_value_ignoring_proof_n': facts, 'schema_decision_value_ignoring_proof_rate': facts / 480,
                     'full_primary_success_n': primary, 'full_primary_success_rate': primary / 480,
                     'additional_literal_citation_or_required_support_failure_n': facts - primary,
                     'additional_literal_citation_or_required_support_failure_rate': (facts - primary) / 480,
                     'source_metrics_sha256': sha(report_path)}
            decomposed.append(entry)
            role_rows[role] = entry
        fact_delta = (role_rows['sft']['schema_decision_value_ignoring_proof_n'] - role_rows['base']['schema_decision_value_ignoring_proof_n']) / 480
        gap_reduction = (role_rows['base']['additional_literal_citation_or_required_support_failure_n'] - role_rows['sft']['additional_literal_citation_or_required_support_failure_n']) / 480
        deltas.append({'seed': seed, 'schema_decision_value_delta': fact_delta,
                       'literal_citation_or_support_gap_reduction': gap_reduction,
                       'sum_equals_primary_delta': fact_delta + gap_reduction,
                       'interpretation': 'Algebraic descriptive components only; no causal attribution to a training mechanism.'})
    posthoc = {'schema_version': 'gpu-grounding-posthoc-descriptive-decomposition-v1',
               'status': 'POSTHOC DESCRIPTIVE; not a preregistered primary metric',
               'definition': 'schema_valid AND decision_correct AND value_correct, ignoring all_citations_exact and required_proof_covered, compared with the unchanged full primary row.success.',
               'denominator': 'All480 presentations per role/seed; same retained rows, no filtering or selection.',
               'inference': 'No bootstrap, confidence interval, hypothesis test or new model inference. These flags mix schema/decision/value behavior; they do not isolate reasoning or causal learning mechanisms.',
               'rows': decomposed, 'additive_descriptive_primary_deltas': deltas,
               'original_primary_statistics_unchanged': True}
    return posthoc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for seed in [17, 29, 43]:
        for role in ['base', 'sft']:
            parser.add_argument('--' + role + str(seed), required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = decompose(vars(args))
    encoded = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    actual = hashlib.sha256(encoded).hexdigest()
    if actual != EXPECTED_OUTPUT_SHA256:
        raise ValueError('Metric bytes or derived result differ from the archived posthoc artifact')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        stream.write(encoded)
    sys.stdout.write(json.dumps({'output': str(args.output), 'sha256': actual, 'model_calls': 0, 'statistical_tests': 0}) + '\n')


if __name__ == '__main__':
    main()
