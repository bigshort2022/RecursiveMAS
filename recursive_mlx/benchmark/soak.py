"""Sustained fresh-cache inference; never a timing or quality sampling replacement."""
import itertools
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from recursive_mas.contracts import identity
from recursive_mlx.resources import host_memory
from recursive_mlx.results import Receipts, RunLock, atomic_json
from recursive_mlx.runner import execute_sample, load_roles, read_samples, runtime_identity

from .measure import _arm_result, _residency, _work
from .protocol import Trial, load_bundles, load_protocol
from .report import REAL_SOAK_SECONDS, SOAK_TIMEOUT_ALLOWANCE_S


def soak(request, budget, emit):
    protocol = load_protocol(request.config)
    if protocol.schema != 2:
        raise ValueError('soak requires a frozen schema 2 campaign')
    if (request.limits, request.memory_budget_bytes, request.reserve_bytes) != (
        protocol.limits, protocol.memory_budget_bytes, protocol.reserve_bytes
    ):
        raise ValueError('soak resources must match the frozen campaign')
    if not request.allow_unqualified:
        raise ValueError('candidate soak requires --allow-unqualified')
    duration = request.soak_duration_s
    if not protocol.synthetic and duration < REAL_SOAK_SECONDS:
        raise ValueError(f'real soak must request at least {REAL_SOAK_SECONDS} seconds of completed resident inference')
    allowance = 0 if protocol.synthetic else SOAK_TIMEOUT_ALLOWANCE_S
    if budget.limits.timeout_s <= duration + allowance:
        raise ValueError(f'soak timeout must exceed its duration plus a {allowance:g} s allowance '
                         'for model load, compilation, warmup and reaping')
    name = request.soak_arm
    arm = protocol.arms[name]
    if arm.backend != 'mlx':
        raise ValueError('soak exercises the native inference worker only')
    bundles = load_bundles(protocol, (name,), check=budget.check)
    _residency(protocol, bundles, (name,))
    data, root = bundles[arm.bundle_id]
    input_samples = {row['id']: row for row in read_samples(protocol.input, budget)}
    ids = tuple(itertools.chain.from_iterable(protocol.warm_blocks))
    if any(i not in input_samples for i in ids):
        raise ValueError('planned soak IDs are absent from the frozen input')
    if any(('frozen_tools' in input_samples[i]) != (protocol.style == 'deliberation') for i in ids):
        raise ValueError('deliberation requires explicit frozen tool results')
    output = Path(request.output)
    resolved = output.resolve()
    if (output.is_symlink() or resolved.is_relative_to(root)
            or any(p.is_relative_to(resolved) for p in (protocol.input, Path(request.config)))):
        raise ValueError('soak destination must be separate from immutable inputs')
    output.mkdir(mode=0o700)
    with RunLock(output):
        receipts = Receipts(output, {'schema': 1, 'kind': 'native-soak', 'protocol_id': protocol.id,
                                     'arm_id': arm.id, 'duration_s': duration, 'trial_limit': request.soak_trial_limit,
                                     'limits': asdict(budget.limits), 'budget': request.memory_budget_bytes,
                                     'reserve': request.reserve_bytes, 'runtime': runtime_identity()})
        import mlx.core as mx

        mx.set_memory_limit(request.memory_budget_bytes)
        mx.set_cache_limit(0)
        roles, inner, outer = load_roles(root, data, budget, request.memory_budget_bytes)
        mx.synchronize()
        host = [host_memory()]
        started = time.monotonic()
        last_observation = started
        work = {'decoder_positions': 0, 'completed_output_tokens': 0}
        for index, sample_id in enumerate(itertools.islice(itertools.cycle(ids), request.soak_trial_limit), 1):
            budget.check()
            sample = input_samples[sample_id]
            trial = Trial(f'soak:{index}', sample_id, 0, name, arm.cache)
            phase = execute_sample(roles, inner, outer, sample['question'], budget, style=protocol.style,
                                   chat_date=protocol.date, cache=arm.cache, compile_selection=arm.compile_selection,
                                   chunk_size=arm.chunk_size, solver_only=arm.solver_only, task=protocol.task,
                                   choice_prompt=protocol.choice_prompt,
                                   frozen_results=sample.get('frozen_tools'))
            mx.synchronize()
            if mx.get_peak_memory() > request.memory_budget_bytes:
                raise MemoryError('soak peak exceeds the declared budget')
            _arm_result(protocol, trial, phase)
            counts = _work(phase)
            for key in work:
                work[key] += counts[key]
            receipts.put(trial.id, {'sample_id': sample_id, 'profile': arm.id,
                                    'output_sha256': identity([phase['token_ids'], phase['retry_token_ids'], phase['text']]),
                                    'work': counts})
            now = time.monotonic()
            if now - last_observation >= 15:
                host.append(host_memory())
                last_observation = now
                emit({'type': 'soak_progress', 'completed': index, 'resident_seconds': now - started})
            if now - started >= duration:
                break
        budget.check()
        elapsed = time.monotonic() - started
        host.append(host_memory())
        result = {'schema': 1, 'run_hash': receipts.run_hash, 'protocol_id': protocol.id, 'arm_id': arm.id,
                  'kind': 'native-soak', 'completed': index, 'requested_seconds': duration,
                  'completed_resident_seconds': elapsed, 'status': ('synthetic_only' if protocol.synthetic else
                  'completed_duration' if elapsed >= duration else 'inconclusive_trial_limit'),
                  'peak_mlx_bytes': mx.get_peak_memory(), 'host_observations': host, 'work': work,
                  'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                  (1 if sys.platform == 'darwin' else 1024), 'thermal': 'unavailable', 'energy': 'unavailable'}
        atomic_json(output / 'soak.json', result)
    return {'output': str(output), 'run_hash': receipts.run_hash, 'completed': index,
            'status': result['status'], 'completed_resident_seconds': elapsed}
