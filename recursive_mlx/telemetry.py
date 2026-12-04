"""Optional benchmark-only wall-clock attribution without extra device waits."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter


_SELECTION = ContextVar('selection_trace', default=None)
_UNTIMED = nullcontext()


class Trace:
    def __init__(self):
        self.seconds = {}
        self.calls = {}
        self.signatures = {}

    @contextmanager
    def time(self, phase):
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[phase] = self.seconds.get(phase, 0.0) + perf_counter() - start
            self.calls[phase] = self.calls.get(phase, 0) + 1

    def select(self, selector, logits, *, compiled):
        key = (tuple(logits.shape), str(logits.dtype))
        trace = None
        if compiled:
            if key not in self.signatures:
                self.signatures[key] = {'shape': list(key[0]), 'dtype': key[1], 'calls': 0,
                                        'python_traces': 0, 'first_graph_call_wall_s': None,
                                        'first_completed_call_wall_s': None}
            trace = self.signatures[key]
        token = _SELECTION.set(trace)
        start = perf_counter()
        try:
            with self.time('selection_graph_wall'):
                pair = selector(logits)
        finally:
            _SELECTION.reset(token)
        if trace is not None:
            trace['calls'] += 1
            if trace['first_graph_call_wall_s'] is None:
                trace['first_graph_call_wall_s'] = perf_counter() - start
        return pair, trace, start

    def observe_selection_wait(self, signature, started):
        if signature is not None and signature['first_completed_call_wall_s'] is None:
            signature['first_completed_call_wall_s'] = perf_counter() - started

    def report(self):
        return {
            'wall_seconds': self.seconds,
            'calls': self.calls,
            'selection_signatures': list(self.signatures.values()),
            'device_event_seconds': None,
            'model_cache_export_import': 'not_attempted',
            'boundary': 'host graph/enqueue and synchronization wall only; neither is device elapsed',
        }


def note_python_trace():
    signature = _SELECTION.get()
    if signature is not None:
        signature['python_traces'] += 1


def wall(budget, phase):
    trace = getattr(budget, 'trace', None)
    return trace.time(phase) if trace is not None else _UNTIMED
