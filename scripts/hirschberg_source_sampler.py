"""Fixed source-dose sampler preserving E0 order within each source."""
from collections import deque
from scripts.hirschberg_e0_matched_control import BatchStream


class CappedSourceStream:
    """One added-source eye per ten examples; other draws remain queued.

    Source queues are populated by the unchanged E0 shuffled stream. This keeps
    the sequence of eye identities within each source, while changing their
    interleaving and number of exposures. No source image is removed.
    """
    def __init__(self, count, added_indices, seed):
        self.added = frozenset(added_indices)
        if count < 2 or not self.added or len(self.added) >= count:
            raise ValueError('Both nonempty source pools required')
        if any(not isinstance(i, int) or i < 0 or i >= count for i in self.added):
            raise ValueError('Added indices must be valid pool indices')
        self.base = BatchStream(count, seed)
        self.pending = {'original': deque(), 'added': deque()}
        self.seen = 0
        self.source_seen = {'original': 0, 'added': 0}

    def take(self, size):
        if size < 1:
            raise ValueError('Positive batch size required')
        batch = []
        while len(batch) < size:
            source = 'added' if (self.seen+1) % 10 == 0 else 'original'
            while not self.pending[source]:
                index = self.base.take(1)[0]
                drawn_source = 'added' if index in self.added else 'original'
                self.pending[drawn_source].append(index)
            batch.append(self.pending[source].popleft())
            self.seen += 1
            self.source_seen[source] += 1
        return batch

    def state(self):
        return {'sampler': 'e0_source_subsequences_added_every_tenth',
                'base': self.base.state(), 'added_indices': sorted(self.added),
                'pending_original': list(self.pending['original']),
                'pending_added': list(self.pending['added']),
                'seen': self.seen, 'source_seen': self.source_seen.copy()}

    def restore(self, state):
        if state['sampler'] != 'e0_source_subsequences_added_every_tenth':
            raise ValueError('Unsupported sampler state')
        self.base.restore(state['base'])
        self.added = frozenset(state['added_indices'])
        self.pending = {'original': deque(state['pending_original']),
                        'added': deque(state['pending_added'])}
        self.seen = state['seen']
        self.source_seen = state['source_seen'].copy()
