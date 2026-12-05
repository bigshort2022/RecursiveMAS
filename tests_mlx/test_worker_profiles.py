"""Actual worker and receipt paths for independent experimental profiles."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from recursive_mlx.admission import accelerator_lease
from recursive_mlx.resources import admit
from recursive_mlx.results import Receipts
from test_runner import make_bundle

CAP = 384 * 1024**2


def build(root, **options):
    root.mkdir(mode=0o700)
    with accelerator_lease():
        admit(CAP, 4 * 1024**3)
        return make_bundle(root, **options)


class WorkerProfiles(unittest.TestCase):
    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, '-B', '-m', 'recursive_mlx', *map(str, args)],
                           text=True, capture_output=True, timeout=120)
        self.assertEqual(p.returncode, code, (p.stdout, p.stderr))
        return json.loads(p.stdout)

    def infer(self, bundle, source, out, *options, code=0):
        return self.cli('run', '--bundle', bundle, '--input', source, '--output', out,
                        '--allow-unqualified', '--memory-budget-bytes', CAP, '--max-context', 256,
                        '--max-samples', 4, '--rounds', 2, '--max-tokens', 3,
                        '--latent-steps', 2, *options, code=code)

    @staticmethod
    def records(output, ids):
        state = json.loads((output / 'run.json').read_text())
        receipts = Receipts(output, state['identity'])
        return [receipts.get(i) for i in ids]

    def test_real_worker_prefix_hit_changes_work_not_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = build(root / 'bundle')
            path = root / 'input.json'
            path.write_text(json.dumps([{'id': i, 'question': 'hello'} for i in ('a', 'b')]))
            out = root / 'pool'
            report = self.infer(manifest, path, out, '--cache', 'ordinary', '--prefix-bytes', 1048576)
            self.assertEqual((report['worker_exit'], report['completed']), (0, 2))
            baseline, hit = self.records(out, ('a', 'b'))
            plain = root / 'plain'
            self.infer(manifest, path, plain, '--cache', 'ordinary')
            for pooled, ordinary in zip((baseline, hit), self.records(plain, ('a', 'b')), strict=True):
                self.assertFalse(any(s.get('prefix_hit') for s in ordinary['stages']))
                self.assertEqual(pooled['token_ids'], ordinary['token_ids'])
                self.assertEqual(pooled['retry_token_ids'], ordinary['retry_token_ids'])
                self.assertEqual(pooled['text'], ordinary['text'])
            self.assertEqual([s['consumed_positions'] for s in baseline['stages']],
                             [s['consumed_positions'] for s in hit['stages']])
            self.assertTrue(hit['stages'][0]['prefix_hit'])
            self.assertEqual(hit['stages'][0]['decoder_positions'], 1)

    def test_batched_resume_keeps_the_uninterrupted_batch_boundaries(self):
        import shutil

        from recursive_mas.contracts import identity

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = build(root / 'bundle')
            source = root / 'input.json'
            source.write_text(json.dumps([{'id': 'a', 'question': 'hello hello hello hello'},
                                          {'id': 'b', 'question': 'hello'}, {'id': 'c', 'question': 'hello'}]))
            whole, resumed = root / 'whole', root / 'resumed'
            options = ('--cache', 'ordinary', '--batch-size', 2)
            self.infer(manifest, source, whole, *options)
            shutil.copytree(whole, resumed)
            # Interrupted after lane 0 of the first batch [a, b] was committed.
            (resumed / f"sample-{identity('b')}.json").unlink()
            (resumed / 'summary.json').unlink()
            child = subprocess.run([sys.executable, '-B', '-m', 'recursive_mlx', 'run', '--bundle', manifest,
                                    '--input', source, '--output', resumed, '--allow-unqualified',
                                    '--memory-budget-bytes', str(CAP), '--max-context', '256', '--max-samples', '4',
                                    '--rounds', '2', '--max-tokens', '3', '--latent-steps', '2',
                                    '--cache', 'ordinary', '--batch-size', '2'],
                                   text=True, capture_output=True, timeout=120)
            self.assertEqual(child.returncode, 0, (child.stdout, child.stderr))
            report = json.loads(child.stdout)
            self.assertEqual((report['completed'], report['resumed']), (3, 2))
            events = [json.loads(line) for line in child.stderr.splitlines() if line.startswith('{')]
            # Lane a is recomputed only to keep the batch shape; its work was already receipted.
            self.assertNotIn('a', {event.get('sample_id') for event in events})
            self.assertIn('b', {event.get('sample_id') for event in events})

            def logical(row):
                return {**row, 'elapsed_s': None,
                        'stages': [{**s, 'elapsed_s': None} for s in row['stages']]}

            expected, again = self.records(whole, ('a', 'b', 'c')), self.records(resumed, ('a', 'b', 'c'))
            self.assertEqual([logical(x) for x in again], [logical(x) for x in expected])

    def test_affine_cache_and_batch_have_distinct_worker_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = build(root / 'bundle', width=128)
            source = root / 'input.json'
            source.write_text(json.dumps([{'id': 'a', 'question': 'hello'},
                                          {'id': 'b', 'question': 'hello hello hello'}]))
            out = root / 'scalar'
            self.infer(manifest, source, out, '--cache', 'ordinary')
            oracle = self.records(out, ('a', 'b'))
            batch = root / 'batch'
            self.infer(manifest, source, batch, '--cache', 'ordinary', '--batch-size', 2)
            rows = self.records(batch, ('a', 'b'))
            self.assertEqual([x['token_ids'] for x in oracle], [x['token_ids'] for x in rows])
            self.assertEqual([x['retry_token_ids'] for x in oracle], [x['retry_token_ids'] for x in rows])
            self.assertTrue(all(x['batch_size'] == 2 for x in rows))
            # Scalar receipts are the per-lane schema oracle: same stages, logical work and token counts.
            for scalar, lane in zip(oracle, rows, strict=True):
                self.assertEqual([(s['role'], s['round']) for s in scalar['stages']],
                                 [(s['role'], s['round']) for s in lane['stages']])
                for want, got in zip(scalar['stages'], lane['stages']):
                    self.assertLessEqual(set(want), set(got), want['role'])
                    for key in ('consumed_positions', 'output_tokens', 'answer_retry', 'kv_bits', 'prefix_hit'):
                        self.assertEqual(want.get(key), got.get(key), (want['role'], key))
                solver = [s for s in lane['stages'] if s['role'] == 'solver']
                retried = [s for s in lane['stages'] if s['role'] == 'solver_answer_retry']
                self.assertEqual(sum(s['output_tokens'] for s in solver), len(lane['token_ids']))
                self.assertEqual(sum(s['output_tokens'] for s in retried), len(lane['retry_token_ids']))
                self.assertEqual(bool(retried), lane['answer_retry'])
            packed = root / 'packed'
            self.infer(manifest, source, packed, '--cache', 'kv4', '--prefill-chunk-size', 16)
            compact = self.records(packed, ('a',))[0]
            self.assertEqual(compact['cache_policy'], 'kv4')
            self.assertLess(compact['stages'][0]['cache_bytes'], oracle[0]['stages'][0]['cache_bytes'])

    def test_additional_styles_execute_their_own_directed_roles(self):
        expected = {'sequential_scaled': ('planner', 'solver'), 'mixture': ('math', 'summarizer'),
                    'distillation': ('expert', 'learner'), 'deliberation': ('reflector', 'toolcaller')}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for style, (first, final) in expected.items():
                with self.subTest(style=style):
                    families = {"sequential_scaled": ("gemma3", "llama", "qwen3_5"),
                                "mixture": ("qwen3", "llama", "mistral", "qwen3_5"),
                                "distillation": ("qwen3_5", "qwen3_5"),
                                "deliberation": ("qwen3_5", "qwen3_5")}[style]
                    manifest = build(root / style, style=style, width=16, families=families)
                    source = root / (style + '.json')
                    sample = {'id': 'a', 'question': 'hello'}
                    source.write_text(json.dumps([sample]))
                    if style == 'deliberation':
                        denied = self.infer(manifest, source, root / 'denied', code=1)
                        self.assertIn('requires explicit frozen', denied['error']['message'])
                        self.assertFalse((root / 'denied').exists())
                        sample['frozen_tools'] = []
                        source.write_text(json.dumps([sample]))
                    out = root / (style + '-results')
                    self.infer(manifest, source, out, '--cache', 'ordinary', '--task', 'choice')
                    [receipt] = self.records(out, ('a',))
                    self.assertEqual(receipt['stages'][0]['role'], first)
                    self.assertIn(final, [s['role'] for s in receipt['stages']])
                    self.assertTrue(receipt['token_ids'])

    def test_code_family_outer_training_runs_for_styles_and_is_refused_for_sequential(self):
        from recursive_mlx.training.style_data import STYLE_RECORD_FIELDS

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sample = {'question': 'Add two numbers.', 'task_family': 'code', 'type': 'functional', 'fn_name': 'add'}
            sample.update({names[0]: 'def add(a, b): return a + b'
                           for names in STYLE_RECORD_FIELDS['distillation'].values()})
            data = root / 'code.jsonl'
            data.write_text(json.dumps(sample) + "\n")
            recipe = {'dataset': str(data), 'task': 'code', 'updates': 1, 'rounds': 2, 'max_length': 256,
                      'max_latent_tokens': 2, 'schedule': 'constant', 'warmup_steps': 0, 'batch_size': 1}
            styled, sequential = build(root / 'distillation', style='distillation'), build(root / 'sequential')
            for bundle, name in ((styled, 'styled'), (sequential, 'sequential')):
                (root / f'{name}.json').write_text(json.dumps({'bundle': str(bundle), **recipe}))
            report = self.cli('train-outer', '--config', root / 'styled.json', '--output', root / 'styled-out',
                              '--memory-budget-bytes', CAP)
            self.assertEqual(set(report['active_links']), {'outer_el', 'outer_le'})
            self.assertGreater(report['supervised_tokens'], 0)
            refused = self.cli('train-outer', '--config', root / 'sequential.json', '--output', root / 'seq-out',
                               '--memory-budget-bytes', CAP, code=1)
            self.assertIn('code task family', refused['error']['message'])
            self.assertFalse((root / 'seq-out' / 'links').exists())

    def test_style_teacher_forced_worker_exports_exact_edge_inventory(self):
        from recursive_mlx.training.style_data import STYLE_RECORD_FIELDS

        # Reference trainers (train/outer/<style>.py): role order and directed outer links, both active at 2 rounds.
        reference = {
            'mixture': (('math', 'code', 'science', 'summarizer'),
                        {'outer_1s', 'outer_2s', 'outer_3s', 'outer_s1', 'outer_s2', 'outer_s3'}),
            'distillation': (('expert', 'learner'), {'outer_el', 'outer_le'}),
            'deliberation': (('reflector', 'toolcaller'), {'outer_rt', 'outer_tr'}),
        }

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for style in ('mixture', 'distillation', 'deliberation'):
                with self.subTest(style=style):
                    bundle = build(root / style, style=style)
                    sample = {'question': 'hello'}
                    sample.update({names[0]: 'hello hello' for names in STYLE_RECORD_FIELDS[style].values()})
                    data = root / (style + '.jsonl')
                    data.write_text(json.dumps(sample) + "\n")
                    cfg = root / (style + '-train.json')
                    cfg.write_text(json.dumps({'bundle': str(bundle), 'dataset': str(data), 'updates': 1,
                                               'rounds': 2, 'max_length': 256, 'max_latent_tokens': 2,
                                               'schedule': 'constant', 'warmup_steps': 0, 'batch_size': 1}))
                    report = self.cli('train-outer', '--config', cfg, '--output', root / (style + '-trained'),
                                      '--memory-budget-bytes', CAP)
                    roles, edges = reference[style]
                    self.assertEqual(set(report['active_links']), edges)
                    self.assertGreater(report['supervised_tokens'], 0)
                    proof = json.loads(Path(report['link_manifest']).read_text())
                    self.assertEqual(set(proof['links']), set(report['active_links']))
                    self.assertEqual(set(proof['inputs']['inner_links']),
                                     {f'inner_{role}' for role in roles})
