"""Run a finite predeclared campaign using the actual owned worker CLI."""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from recursive_mlx.results import private_directory

from .evaluate import evaluation_inputs
from .protocol import load_protocol
from .report import MIN_QUALITY_PROMPTS, REAL_SOAK_SECONDS, SOAK_TIMEOUT_ALLOWANCE_S


_LATENCY = ('median_speedup', 'median_speedup_lower95', 'p95_ratio', 'p95_ratio_upper95')
_SPEED_LABEL = 'speed claim: qualifies only with a passing paired latency gate'
_CAPACITY_LABEL = ('capacity/correctness profile with no speed claim: these measured ratios disclose its '
                   'latency tradeoff and must not be reported as faster')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--gold', required=True, type=Path)
    parser.add_argument('--evaluation-plan', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--trial-limit', type=int, required=True)
    parser.add_argument('--fixture', action='store_true', help='Allow a synthetic-only short smoke campaign.')
    args = parser.parse_args(argv)
    protocol = load_protocol(args.protocol)
    if protocol.schema != 2 or protocol.synthetic != args.fixture:
        parser.error('schema 2 and an explicit matching --fixture/real policy are required')
    if not args.fixture and args.evaluation_plan is None:
        parser.error('real campaigns require --evaluation-plan frozen by freeze-evaluation before generation')
    duration = 0.01 if args.fixture else REAL_SOAK_SECONDS
    allowance = 0 if args.fixture else SOAK_TIMEOUT_ALLOWANCE_S
    if not 1 <= args.trial_limit <= 100000 or protocol.limits.timeout_s <= duration + allowance:
        parser.error(f'campaign requires a bounded trial cap and an operation timeout longer than the soak '
                     f'plus a {allowance:g} s allowance; one absolute deadline must also cover model load, '
                     'compilation, warmup and teardown')
    warm = {sample for block in protocol.warm_blocks for sample in block}
    if not args.fixture and (len(protocol.warmups) < 2 or len(protocol.warm_blocks) < 5
                             or len(warm) < MIN_QUALITY_PROMPTS or len(protocol.cold_prompts) < 10):
        parser.error(f'real campaigns require the predeclared minimum warmups, blocks, cold pairs and '
                     f'{MIN_QUALITY_PROMPTS} distinct warm prompts, the fewest the quality gate can pass')
    try:
        evaluation_inputs(protocol, args.gold, args.evaluation_plan)
    except ValueError as exc:
        parser.error(str(exc))
    destination = args.output.absolute()
    inputs = (args.protocol.resolve(), args.gold.resolve(), protocol.input,
              *(arm.bundle.parent for arm in protocol.arms.values()))
    if args.evaluation_plan is not None:
        inputs += (args.evaluation_plan.resolve(),)
    target = destination.resolve()
    if any(target.is_relative_to(p) or p.is_relative_to(target) for p in inputs):
        parser.error('campaign output cannot overlap frozen inputs')
    destination.mkdir(mode=0o700)
    trials = destination / "trials"
    trials.mkdir(mode=0o700)
    private_directory(destination)
    limits = protocol.limits
    common = ('--protocol', args.protocol, '--allow-unqualified', '--memory-budget-bytes', protocol.memory_budget_bytes,
              '--host-reserve-bytes', protocol.reserve_bytes, '--max-context', limits.max_context,
              '--max-samples', limits.max_samples, '--rounds', limits.rounds, '--latent-steps', limits.latent_steps,
              '--max-tokens', limits.max_tokens, '--timeout-s', limits.timeout_s)

    def run(*command):
        child = subprocess.run([sys.executable, '-B', '-m', 'recursive_mlx', *map(str, command)],
                               stdout=subprocess.PIPE, text=True)
        if child.returncode:
            raise SystemExit(f"campaign step {command[0]} failed ({child.returncode}): {child.stdout.rstrip()}")
        return json.loads(child.stdout)

    scoring = ('--evaluation-plan', args.evaluation_plan) if args.evaluation_plan is not None else ()
    run('benchmark', *common, *scoring, '--output', trials / 'warm')
    rng = random.Random(protocol.seed)
    for index, _ in enumerate(protocol.cold_prompts):
        arms = list(protocol.arms)
        rng.shuffle(arms)
        for arm in arms:
            run('benchmark', *common, *scoring, '--output', trials / f'cold-{index}-{arm}',
                '--cold-trial', f'{index}:{arm}')
    reliability = run('soak', *common, '--output', destination / 'soak',
                      '--duration-s', duration, '--trial-limit', args.trial_limit)
    evaluation = run('qualify', '--protocol', args.protocol, '--reports', trials, '--gold', args.gold,
                     '--output', destination / 'evaluation.json', *scoring)
    report = json.loads((destination / 'evaluation.json').read_text())
    parity = not report['parity_failures'] and not report.get('observations', {}).get('cold_parity_failures')
    timing = report['timing']
    latency = {key: timing.get(key) for key in _LATENCY}
    if protocol.claim == 'speed':
        timing_gate = timing['status']
    else:
        timing_gate = 'disclosed' if None not in latency.values() else 'not_measured'
    gates = {'quality': report['quality']['status'], 'timing': timing_gate,
             'parity': 'pass' if parity else 'fail',
             'soak': 'pass' if reliability['status'] == 'completed_duration' else reliability['status']}
    required = all(status == ('disclosed' if name == 'timing' and protocol.claim == 'capacity' else 'pass')
                   for name, status in gates.items())
    if args.fixture:
        verdict = 'synthetic_only'
    else:
        verdict = 'requires_independent_gates' if required else 'required_gates_not_passed'
    disclosure = {'claim': protocol.claim, 'timing_status': timing['status'], **latency,
                  'label': _SPEED_LABEL if protocol.claim == 'speed' else _CAPACITY_LABEL}
    print(json.dumps({'evaluation': evaluation, 'soak': reliability, 'gates': gates, 'latency': disclosure,
                      'qualification': verdict}))
    return int(not args.fixture and not required)


if __name__ == '__main__':
    sys.exit(main())
