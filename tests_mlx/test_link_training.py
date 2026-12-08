import importlib.util
import math
import unittest

import mlx.core as mx
import numpy as np


class LinkTrainingTests(unittest.TestCase):
    def setUp(self):
        device = mx.default_device()
        self.addCleanup(mx.set_default_device, device)
        mx.set_default_device(mx.cpu)

    def test_inner_shift_and_microbatch_token_weighting(self):
        from recursive_mlx.training.inner import InnerExample, inner_objective

        embeddings = mx.array([[1.0, 2.0], [2.0, -1.0], [-1.0, 3.0], [0.5, 1.0]])

        class Base:
            def embed(self, ids):
                return embeddings[mx.array(ids, dtype=mx.int32)][None]

            def hidden(self, x):
                return mx.cumsum(x, axis=1)

        batch = [InnerExample((0, 1, 2), mx.array([[True, False, True]])), InnerExample((0, 3, 1))]
        pairs = [(np.array([3, 1]), np.array([-1, 3])),
                 (np.array([1, 2]), np.array([0.5, 1])),
                 (np.array([1.5, 3]), np.array([2, -1]))]
        cos = np.array([1 - (p @ t) / (np.linalg.norm(p) * np.linalg.norm(t)) for p, t in pairs])
        mse = np.array([np.mean((p - t) ** 2) for p, t in pairs])
        expected_grad = np.mean([np.mean((p-t)*p)*2 for p, t in pairs])

        def loss(scale):
            return inner_objective(Base(), lambda h: scale * h, batch, mse_weight=0.3)

        result = loss(mx.array(1.0))
        self.assertAlmostEqual(result['loss'].item(), (cos + 0.3 * mse).mean(), places=6)
        self.assertAlmostEqual(result['adapter_cosine_loss'].item(), cos.mean(), places=6)
        self.assertAlmostEqual(mx.grad(lambda s: loss(s)['loss'])(mx.array(1.0)).item(), 0.3 * expected_grad, places=6)

    def test_alignment_vector_epsilon_backward_and_empty_mask(self):
        from recursive_mlx.training.losses import alignment_sums

        p = mx.array([[[3e-10, 4e-10], [0.0, 0.0], [2.0, -3.0]]])
        t = mx.array([[[5e-10, 0.0], [0.0, -4e-10], [2.0, 4.0]]])
        keep = mx.array([[True, True, False]])
        def loss(x, mask):
            return alignment_sums(x, t, mask)[0]
        self.assertAlmostEqual(loss(p, keep).item(), 2 - 0.0015, places=6)
        expected = [[[-4.91e6, 0.12e6], [0, 4e6], [0, 0]]]
        np.testing.assert_allclose(np.array(mx.grad(loss)(p, keep)), expected, rtol=1e-5, atol=1e-5)
        empty = mx.zeros_like(keep)
        self.assertEqual(loss(p, empty).item(), 0.0)
        np.testing.assert_array_equal(np.array(mx.grad(loss)(p, empty)), 0)

    def test_ignored_labels_are_safe_before_cross_entropy(self):
        from recursive_mlx.training.losses import masked_cross_entropy

        logits = mx.array([[[3.0, -1.0], [-2.0, 2.0], [0.0, 1.0]]])
        labels = mx.array([[-100, 1, -100]])
        value, gradient = mx.value_and_grad(masked_cross_entropy)(logits, labels)
        self.assertAlmostEqual(value.item(), math.log1p(math.exp(-4)), places=6)
        prob = 1 / (1 + math.exp(4))
        np.testing.assert_allclose(np.array(gradient), [[[0, 0], [prob, -prob], [0, 0]]], atol=1e-6)
        value, gradient = mx.value_and_grad(masked_cross_entropy)(logits, mx.full((1, 3), -100))
        self.assertEqual(value.item(), 0.0)
        np.testing.assert_array_equal(np.array(gradient), 0)
        value, gradient = mx.value_and_grad(masked_cross_entropy)(logits[:, :0], labels[:, :0])
        self.assertEqual(value.item(), 0.0)
        self.assertEqual(gradient.shape, (1, 0, 2))

    def test_recursive_final_and_weighted_losses_and_full_gradients(self):
        from recursive_mlx.training.optim import adamw_step
        from recursive_mlx.training.outer import active_outer_edges, outer_objective

        fixture = RecursiveFixture()
        initial = fixture.weights
        def loss(weights, *args):
            return outer_objective(*fixture.inputs(weights, *args), rounds=3)["loss"]
        for final_label in (3, 5):
            value, grad = mx.value_and_grad(loss)(initial, final_label)
            expected = fixture.oracle(initial, final_label, rounds=3)
            np.testing.assert_allclose(value.item(), expected[-1], atol=1e-5, rtol=1e-4)
            for edge in initial:
                expected_grad = np.zeros_like(np.array(initial[edge]))
                for i in np.ndindex(expected_grad.shape):
                    plus = {key: np.array(weight, dtype=np.float64) for key, weight in initial.items()}
                    minus = {key: weight.copy() for key, weight in plus.items()}
                    plus[edge][i] += 1e-4
                    minus[edge][i] -= 1e-4
                    expected_grad[i] = (fixture.oracle(plus, final_label, rounds=3)[-1] -
                                        fixture.oracle(minus, final_label, rounds=3)[-1]) / 2e-4
                np.testing.assert_allclose(np.array(grad[edge]), expected_grad, atol=1e-5, rtol=1e-4)
            self.assertGreater(float(mx.linalg.norm(grad['outer_31']).item()), 1e-4)
        np.testing.assert_array_compare(np.not_equal, np.array(grad['outer_12']).ravel(),
                                        np.array(mx.grad(loss)(initial, 3)['outer_12']).ravel())
        updated, state = adamw_step(initial, grad, {}, learning_rate=0.02, weight_decay=0.01)
        self.assertEqual(set(state), set(active_outer_edges(3)))
        self.assertGreater(float(mx.linalg.norm(updated['outer_31'] - initial['outer_31']).item()), 0)

        weighted = outer_objective(*fixture.inputs(initial, 5), rounds=3, supervise_final_only=False,
                                   non_last_loss_weight=0.4)
        expected = fixture.oracle(initial, 5, rounds=3)
        np.testing.assert_allclose([x.item() for x in weighted['round_losses']], expected, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(weighted['loss'].item(), expected[-1] + 0.4 * np.mean(expected[:-1]), atol=1e-5)

    def test_feedback_is_fp32_before_insertion_into_lower_precision_planner(self):
        from recursive_mlx.training.outer import TeacherForcedPack, outer_objective

        fixture = RecursiveFixture(activation_dtype=mx.float16, sparse_targets=True)
        models, inner, edges, pack = fixture.inputs(fixture.weights, 3)
        original = pack.feedback_planner

        def feedback(slot):
            self.assertEqual(slot.dtype, mx.float32)
            return original(slot)

        rec = TeacherForcedPack(pack.planner, pack.refiner, pack.solver, feedback)
        result = outer_objective(models, inner, edges, rec, rounds=2, max_latent_tokens=1)
        expected = fixture.oracle(fixture.weights, 3, rounds=2, cap=1)
        np.testing.assert_allclose(result['loss'].item(), expected[-1], atol=2e-3)

    def test_one_round_feedback_does_not_decay_or_advance_moments(self):
        from recursive_mlx.training.optim import adamw_step
        from recursive_mlx.training.outer import active_outer_edges, outer_objective

        fixture = RecursiveFixture()
        initial = fixture.weights
        def loss(weights):
            return outer_objective(*fixture.inputs(weights, 3), rounds=1)["loss"]
        expected = fixture.oracle(initial, 3, rounds=1)
        value, all_grads = mx.value_and_grad(loss)(initial)
        np.testing.assert_allclose(value.item(), expected[-1], atol=1e-5, rtol=1e-4)
        self.assertEqual(set(active_outer_edges(1)), {'outer_12', 'outer_23'})
        active = {edge: all_grads[edge] for edge in active_outer_edges(1)}
        p1, s1 = adamw_step(initial, active, {}, learning_rate=0.03, weight_decay=0.2)
        self.assertNotIn('outer_31', s1)
        np.testing.assert_array_equal(np.array(p1['outer_31']), np.array(initial['outer_31']))
        zero = {'outer_31': mx.zeros_like(p1['outer_31'])}
        p2, s2 = adamw_step(p1, zero, s1, learning_rate=0.03, weight_decay=0.2)
        self.assertEqual(s2['outer_31'].step, 1)
        np.testing.assert_allclose(np.array(p2['outer_31']), np.array(p1['outer_31']) * (1 - 0.03 * 0.2))
        p3, s3 = adamw_step(p2, active, s2, learning_rate=0.03, weight_decay=0.2)
        self.assertEqual(s3['outer_31'].step, 1)
        np.testing.assert_array_equal(np.array(p3['outer_31']), np.array(p2['outer_31']))

    def test_reference_adamw_accumulation_schedule_clipping_and_decay(self):
        from recursive_mlx.training.optim import (
            accumulate_gradients, adamw_step, inner_gradient_scale, learning_rate_at,
        )

        params = {'layer.weight': mx.array([[1.0, 2.0]]), 'layer.bias': mx.array([3.0]),
                  'pre_ln.weight': mx.array([0.6, -1.4])}
        raw_grads = [
            {'layer.weight': [[2.0, -3.0]], 'layer.bias': [2.5], 'pre_ln.weight': [-0.9, 0.8]},
            {'layer.weight': [[1.0, 2.0]], 'layer.bias': [-1.0], 'pre_ln.weight': [0.6, 0.5]},
        ]
        m, v = {}, {}
        state, expected = {}, {key: np.array(val, dtype=np.float64) for key, val in params.items()}
        self.assertEqual(inner_gradient_scale(2), 0.25)
        for step, rate in enumerate([0.0, 0.05, 0.1, 0.05], 1):
            lr = learning_rate_at(0.1, step - 1, schedule='cosine', warmup_steps=2, total_steps=4)
            self.assertAlmostEqual(rate, lr)
            gradient = {}
            for j, batch in enumerate(raw_grads):
                gradient = accumulate_gradients(gradient, {key: mx.array(value) * ((-1) ** (step+j))
                                                           for key, value in batch.items()})
            self.assertAlmostEqual(learning_rate_at(0.1, step - 1, schedule='constant', warmup_steps=2,
                                                    total_steps=4), min((step - 1) / 2, 1) * 0.1)
            params, state = adamw_step(params, gradient, state, learning_rate=lr, weight_decay=0.2,
                                       inner=True, max_grad_norm=0.3, gradient_scale=inner_gradient_scale(2))
            g = {key: (np.array(raw_grads[0][key]) - np.array(raw_grads[1][key])) * ((-1) ** step) / 4
                 for key in expected}
            clip = min(0.3 / (math.sqrt(sum(np.sum(x**2) for x in g.values())) + 1e-6), 1)
            for key in expected:
                grad = g[key] * clip
                m[key] = 0.9 * m.get(key, 0) + 0.1 * grad
                v[key] = 0.95 * v.get(key, 0) + 0.05 * grad**2
                decay = 0.2 if key == 'layer.weight' else 0
                expected[key] = (expected[key] * (1 - lr * decay) - lr * m[key] / (1 - 0.9**step) /
                                 (np.sqrt(v[key] / (1 - 0.95**step)) + 1e-8))
                np.testing.assert_allclose(np.array(params[key]), expected[key], rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(np.array(state[key].mean), m[key], rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(np.array(state[key].variance), v[key], rtol=1e-6, atol=1e-7)
                self.assertEqual(state[key].step, step)

    def test_recomputation_preserves_frozen_model_input_gradients(self):
        from recursive_mlx.training.outer import outer_objective

        fixture = RecursiveFixture()

        def loss(params, recompute):
            return outer_objective(*fixture.inputs(params, 4), rounds=3, recompute=recompute)['loss']

        value_grad = mx.value_and_grad(loss)
        expected, expected_grad = value_grad(fixture.weights, False)
        value, gradient = value_grad(fixture.weights, True)
        self.assertAlmostEqual(value.item(), expected.item(), places=6)
        for edge in gradient:
            np.testing.assert_allclose(np.array(gradient[edge]), np.array(expected_grad[edge]),
                                       atol=1e-5, rtol=1e-4)

    def test_native_inner_update_reduces_the_alignment_loss(self):
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten
        from recursive_mlx.links import InnerLink
        from recursive_mlx.training.inner import InnerExample, apply_link, inner_objective
        from recursive_mlx.training.optim import adamw_step

        embedding = mx.array([[1.0, 0.4, -0.9], [0.4, -1.2, 0.3], [-0.9, 0.3, 1.7]])

        class Base:
            def embed(self, ids):
                return embedding[mx.array(ids)][None]

            def hidden(self, x):
                return mx.tanh(mx.cumsum(x, axis=1))

        link = InnerLink(3)
        rng = np.random.default_rng(61)
        initial = {key: mx.array(rng.normal(0, 0.5, value.shape), dtype=mx.float32)
                   for key, value in tree_flatten(link.parameters())}
        link.update(tree_unflatten(list(initial.items())))
        examples = [InnerExample((0, 1, 2), loss_mask=mx.array([[False, True, True]]))]

        def loss():
            return inner_objective(Base(), lambda h: apply_link(link, h), examples, mse_weight=0.2)['loss']

        before, grads = nn.value_and_grad(link, loss)()
        updated, _ = adamw_step(initial, dict(tree_flatten(grads)), {}, learning_rate=0.01,
                                weight_decay=0.0, inner=True)
        link.update(tree_unflatten(list(updated.items())))
        self.assertLess(loss().item(), before.item())

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                         'pinned PyTorch/Transformers optimizer oracle unavailable')
    def test_inner_adamw_groups_clipping_and_schedule_match_pytorch(self):
        """Oracle: torch AdamW(betas .9/.95) over train_inner.build_optimizer's groups (decay only for
        non-bias matrices), clip_grad_norm_, and transformers' cosine warmup schedule. Summed microbatch
        gradients carry the 1/acc^2 Accelerate scale checked against real Accelerate elsewhere."""
        import torch
        from transformers import get_cosine_schedule_with_warmup

        from recursive_mlx.training.optim import adamw_step, inner_gradient_scale, learning_rate_at

        initial = {'layer.weight': [[1.0, 2.0]], 'layer.bias': [3.0], 'pre_ln.weight': [0.6, -1.4]}
        raw_grads = [
            {'layer.weight': [[2.0, -3.0]], 'layer.bias': [2.5], 'pre_ln.weight': [-0.9, 0.8]},
            {'layer.weight': [[1.0, 2.0]], 'layer.bias': [-1.0], 'pre_ln.weight': [0.6, 0.5]},
        ]
        pt = {name: torch.nn.Parameter(torch.tensor(value)) for name, value in initial.items()}
        groups = [{'params': [p for n, p in pt.items() if not (p.ndim == 1 or n.endswith('.bias'))],
                   'weight_decay': 0.2, 'lr': 0.1},
                  {'params': [p for n, p in pt.items() if p.ndim == 1 or n.endswith('.bias')],
                   'weight_decay': 0.0, 'lr': 0.1}]
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=2, num_training_steps=4,
                                                    num_cycles=0.5)
        params, state = {name: mx.array(value) for name, value in initial.items()}, {}
        for step in range(1, 5):
            rate = optimizer.param_groups[0]['lr']
            self.assertAlmostEqual(learning_rate_at(0.1, step - 1, schedule='cosine', warmup_steps=2,
                                                    total_steps=4), rate)
            summed = {name: sum(np.array(batch[name]) * (-1) ** (step + j) for j, batch in enumerate(raw_grads))
                      for name in initial}
            for name, parameter in pt.items():
                parameter.grad = torch.tensor(summed[name] * inner_gradient_scale(2), dtype=torch.float32)
            torch.nn.utils.clip_grad_norm_(pt.values(), 0.3)
            optimizer.step()
            scheduler.step()
            params, state = adamw_step(params, {name: mx.array(value) for name, value in summed.items()}, state,
                                       learning_rate=rate, weight_decay=0.2, inner=True, max_grad_norm=0.3,
                                       gradient_scale=inner_gradient_scale(2))
            for name, parameter in pt.items():
                np.testing.assert_allclose(np.array(params[name]), parameter.detach().numpy(), rtol=1e-5, atol=1e-6)
                moments = optimizer.state[parameter]
                np.testing.assert_allclose(np.array(state[name].mean), moments['exp_avg'].numpy(),
                                           rtol=1e-5, atol=1e-7)
                np.testing.assert_allclose(np.array(state[name].variance), moments['exp_avg_sq'].numpy(),
                                           rtol=1e-5, atol=1e-9)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional independent PyTorch oracle unavailable')
    def test_near_zero_cosine_gradient_matches_pytorch(self):
        import torch
        from recursive_mlx.training.losses import alignment_sums

        value = [[3e-10, 4e-10], [0.0, 0.0]]
        target = [[5e-10, 0.0], [0.0, -4e-10]]
        pt_value = torch.tensor(value, requires_grad=True)
        loss = (1 - torch.nn.functional.cosine_similarity(pt_value, torch.tensor(target))).sum()
        loss.backward()
        mlx_loss, grad = mx.value_and_grad(lambda p: alignment_sums(p, mx.array(target), mx.array([True, True]))[0])(mx.array(value))
        self.assertAlmostEqual(mlx_loss.item(), loss.item(), places=6)
        np.testing.assert_allclose(np.array(grad), pt_value.grad.numpy(), rtol=1e-5, atol=1e-5)


class RecursiveFixture:
    # Three distinguishable fixed causal decoders with tied heads and nonlinear
    # fixed inner links. The NumPy oracle uses the same raw weights, not MLX outputs.
    def __init__(self, activation_dtype=mx.float32, sparse_targets=False):
        rng = np.random.default_rng(93)
        self.activations = activation_dtype
        self.sparse_targets = sparse_targets
        self.roles = ('planner', 'critic', 'solver')
        self.embeds = {role: mx.array(rng.normal(0, 0.55, (7, 3)), dtype=mx.float32) for role in self.roles}
        self.transitions = {role: mx.array(rng.normal(0, 0.65, (3, 3)), dtype=mx.float32) for role in self.roles}
        self.inner = {role: mx.array(rng.normal(0, 0.55, (3, 3)), dtype=mx.float32) for role in self.roles}
        self.frozen = [*self.embeds.values(), *self.transitions.values(), *self.inner.values()]
        self.weights = {edge: mx.array(rng.normal(0, 0.7, (3, 3)), dtype=mx.float32)
                        for edge in ('outer_12', 'outer_23', 'outer_31')}

    def inputs(self, params, final_label):
        from recursive_mlx.training.outer import StagePack, TeacherForcedPack

        fixture = self
        class Base:
            def __init__(self, role):
                self.role = role

            def hidden(self, input_embeddings):
                x = input_embeddings.astype(mx.float32)
                return mx.tanh(mx.cumsum(x @ fixture.transitions[self.role], axis=1)).astype(fixture.activations)

            def logits(self, hidden):
                return hidden.astype(mx.float32) @ fixture.embeds[self.role].T

        def stage(role, prefix, suffix, labels, slot=None):
            e = self.embeds[role]
            before, after = e[mx.array(prefix)], e[mx.array(suffix)]
            pieces = (before, after) if slot is None else (before, slot, after)
            n = len(prefix) + (0 if slot is None else slot.shape[0])
            indices = tuple(n + i for i, label in enumerate(labels) if label != -100)
            target = mx.array([[-100] * n + labels])
            return StagePack(mx.concatenate([x.astype(self.activations) for x in pieces])[None], target, indices)

        suffix = (0, final_label, 2, 1) if self.sparse_targets else (0, final_label, 1)
        labels = [-100, final_label, -100, 1] if self.sparse_targets else [-100, final_label, 1]

        def outer(edge, h):
            return (h.astype(mx.float32) @ params[edge]).astype(self.activations)

        pack = TeacherForcedPack(
            stage('planner', (0,), (1, 2), [1, 2]),
            lambda x: stage('critic', (2,), (1, 3, 4), [-100, 3, 4], x),
            lambda x: stage('solver', (4,), suffix, labels, x),
            lambda x: stage('planner', (3,), (2, 1), [2, 1], x),
        )
        return ({role: Base(role) for role in self.roles},
                {role: lambda h, role=role: mx.tanh(h.astype(mx.float32) @ self.inner[role]) for role in self.roles},
                {edge: lambda h, edge=edge: outer(edge, h) for edge in params}, pack)

    def oracle(self, weights, target, *, rounds, cap=0):
        weights = {key: np.array(val, dtype=np.float64) for key, val in weights.items()}
        es = {role: np.array(e, dtype=np.float64) for role, e in self.embeds.items()}
        hs = {role: np.array(w, dtype=np.float64) for role, w in self.transitions.items()}
        ins = {role: np.array(w, dtype=np.float64) for role, w in self.inner.items()}

        def hidden(role, before, after, slot=None):
            parts = (es[role][before], es[role][after]) if slot is None else (es[role][before], slot, es[role][after])
            return np.tanh(np.cumsum(np.concatenate(parts) @ hs[role], axis=0))

        def project(role, edge, h):
            projected = np.tanh(h @ ins[role]) @ weights[edge]
            return projected[:cap] if cap else projected

        out, feedback = [], None
        for _ in range(rounds):
            p = hidden('planner', [0], [1, 2]) if feedback is None else hidden('planner', [3], [2, 1], feedback)
            c = hidden('critic', [2], [1, 3, 4], project('planner', 'outer_12', p[-2:]))
            if self.sparse_targets:
                s = hidden('solver', [4], [0, target, 2, 1], project('critic', 'outer_23', c[-2:]))
                prediction, assistant = s[[-4, -2]], s[[-3, -1]]
            else:
                s = hidden('solver', [4], [0, target, 1], project('critic', 'outer_23', c[-2:]))
                prediction, assistant = s[-3:-1], s[-2:]
            logits = prediction @ es['solver'].T
            out.append(np.mean(np.logaddexp.reduce(logits, axis=-1) - logits[[0, 1], [target, 1]]))
            feedback = project('solver', 'outer_31', assistant)
        return out
