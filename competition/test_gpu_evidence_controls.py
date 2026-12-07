"""Portable-control I/O and fixed measured-artifact boundaries."""

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from competition import gpu_evidence_baselines as baselines
from competition import gpu_evidence_controls as controls


class PortableControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.prepared = cls.root / 'prepared'
        controls.prepare(cls.prepared)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_parser_bytes_and_fixed_measured_prompts_are_preserved(self):
        self.assertEqual(baselines.sha(Path(baselines.__file__)),
                         'ccb59f9c2f280be9e615023722049a926cd200168d7e0d896f6dbc48aa80186c')
        self.assertEqual(baselines.sha(self.prepared / 'fewshot.test.prompts.jsonl'),
                         'ee2f4f97016acdaea40b350d6f3b51da8689657a0117558fcd1bad90325482ca')
        release = controls.load_release()
        for name, expected in release['outputs_sha256'].items():
            self.assertEqual(baselines.sha(self.prepared / name), expected)
        original = baselines.load_jsonl(self.prepared / 'dataset/test.prompts.jsonl')
        transformed = baselines.load_jsonl(self.prepared / 'fewshot.test.prompts.jsonl')
        suffix = (controls.ASSETS / 'demonstration-system-suffix.txt').read_text()
        self.assertEqual(len(transformed), 480)
        for before, after in zip(original, transformed, strict=True):
            expected = copy.deepcopy(before)
            expected['messages'][0]['content'] += suffix
            self.assertEqual(after, expected)
            self.assertEqual(len(after['messages']), 2)
        self.assertEqual(sorted(path.name for path in (self.prepared / 'model-inputs').iterdir()),
                         ['test.prompts.jsonl'])

    def test_existing_or_checkout_outputs_and_resolved_symlinks_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'fresh output'):
            controls.prepare(self.prepared)
        with self.assertRaisesRegex(ValueError, 'outside the checkout'):
            controls.prepare(controls.ROOT / 'unwanted-controls')
        alias = self.root / 'checkout-alias'
        alias.symlink_to(controls.ROOT, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'outside the checkout'):
            controls.outside_checkout(alias / 'unwanted-cache')

    def test_changed_fixed_asset_fails_before_creating_output(self):
        assets = self.root / 'tampered-assets'
        shutil.copytree(controls.ASSETS, assets)
        (assets / 'demonstration-system-suffix.txt').write_text('Changed demonstration')
        target = self.root / 'must-not-exist'
        with (mock.patch.object(controls, 'ASSETS', assets),
              self.assertRaisesRegex(ValueError, 'Fixed training demonstration')):
            controls.prepare(target)
        self.assertFalse(target.exists())

    def test_partial_and_malformed_two_shot_rows_keep_all480_denominators(self):
        predictions = self.root / 'partial-predictions.jsonl'
        first = (self.prepared / 'rules.predictions.jsonl').read_text().splitlines()[0]
        predictions.write_text(first + '\ninvalid json\n')
        target = self.root / 'partial-scores'
        controls.score(self.prepared, target, predictions)
        report = json.loads((target / 'two_shot_base.metrics.json').read_text())
        self.assertEqual(report['expected_presentations'], 480)
        self.assertEqual(len(report['rows']), 480)
        self.assertEqual(report['missing_predictions'], 479)
        self.assertEqual(report['malformed_prediction_line_numbers'], [2])
        self.assertEqual(sum('missing_prediction' in row['failure_reasons'] for row in report['rows']), 479)

    def test_generation_routes_exact_policy_to_unchanged_worker_and_anonymous_cache(self):
        output, cache = self.root / 'mock-generation', self.root / 'mock-cache'
        requests = []

        def worker(command, **kwargs):
            self.assertEqual(command[1:3], ['-m', 'competition.gpu_evidence_reproduce_worker'])
            self.assertEqual(kwargs['cwd'], controls.ROOT)
            environment = kwargs['env']
            self.assertEqual(environment['HF_HUB_DISABLE_IMPLICIT_TOKEN'], '1')
            for key in ['HF_HOME', 'HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE']:
                self.assertFalse(Path(environment[key]).is_relative_to(controls.ROOT))
            request = json.loads(Path(command[-1]).read_text())
            requests.append(request)
            self.assertEqual(request['role'], 'base')
            self.assertEqual(request['stage_wall_seconds'], 3150)
            self.assertEqual(request['expected_rows'], 480)
            self.assertEqual(request['expected_prompts_sha256'],
                             'ee2f4f97016acdaea40b350d6f3b51da8689657a0117558fcd1bad90325482ca')
            if not request['prepare_only']:
                target = Path(request['output'])
                target.mkdir()
                (target / 'predictions.jsonl').write_text('')
                (target / 'summary.json').write_text('{}')
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(controls.subprocess, 'run', side_effect=worker):
            result = controls.generate(self.prepared, output, cache)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([row['prepare_only'] for row in requests], [True, False])
        self.assertEqual(baselines.sha(requests[0]['config']),
                         'a6e36e0a10bbad733ad0dbb0961a93ecec87f32d09cc2c315d24a00a2a61eb99')

    def test_failed_artifact_preparation_never_starts_generation_or_retries(self):
        output = self.root / 'failed-generation'
        with mock.patch.object(controls.subprocess, 'run', side_effect=subprocess.TimeoutExpired('worker', 1200)) as run:
            result = controls.generate(self.prepared, output, self.root / 'failed-cache')
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['failed_phase'], 'download')
        self.assertEqual(result['model_responses_generated'], 0)
        self.assertTrue((output / 'completion.json').is_file())


if __name__ == '__main__':
    unittest.main()
