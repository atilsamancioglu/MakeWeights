"""Interpolated Kneser-Ney n-gram models: the bars the hand-written transformer has to clear."""
import numpy as np

from data import V, load


class KN:
    def __init__(self, train, order=3, discount=0.8):
        self.order, self.D = order, discount
        self.tables = []
        for n in range(1, order + 1):
            key = self.key([train[i:len(train) - n + 1 + i] for i in range(n)])
            grams, counts = np.unique(key, return_counts=True)
            self.tables.append([grams, counts])
        for n in range(order - 1, 0, -1):  # lower orders count distinct left contexts instead of occurrences
            left_removed = self.tables[n][0] % V ** n
            self.tables[n - 1] = list(np.unique(left_removed, return_counts=True))
        self.contexts = [self.context(g, c) for g, c in self.tables]

    @staticmethod
    def key(columns):
        key = np.zeros(len(columns[0]), dtype=np.int64)
        for c in columns:
            key = key * V + c
        return key

    @staticmethod
    def context(grams, counts):
        ctx, start = np.unique(grams // V, return_index=True)
        return ctx, np.add.reduceat(counts, start), np.diff(np.append(start, len(grams)))

    @staticmethod
    def find(keys, query, *values):
        at = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
        hit = keys[at] == query
        return [np.where(hit, v[at], 0) for v in values]

    def prob(self, history, y, max_n=None):
        """history: [N, k] previous tokens, oldest first, -1 where the window has no token."""
        p = np.full(len(y), 1 / V)
        for n in range(1, (max_n or self.order) + 1):
            h = history[:, history.shape[1] - n + 1:] if n > 1 else history[:, :0]
            ok = (h >= 0).all(1)
            ctx = self.key([h[:, i] for i in range(n - 1)]) if n > 1 else np.zeros(len(y), dtype=np.int64)
            count, = self.find(self.tables[n - 1][0], ctx * V + y, self.tables[n - 1][1])
            total, kinds = self.find(self.contexts[n - 1][0], ctx, *self.contexts[n - 1][1:])
            use = ok & (total > 0)
            t = np.maximum(total, 1)
            p = np.where(use, np.maximum(count - self.D, 0) / t + self.D * kinds / t * p, p)
        return p


def flatten(windows, k):
    padded = np.pad(windows, ((0, 0), (k - 1, 0)), constant_values=-1)
    history = np.stack([padded[:, i:i + windows.shape[1] - 1] for i in range(k)], -1)
    return history.reshape(-1, k), windows[:, 1:].reshape(-1)


if __name__ == "__main__":
    train, dev, test = load()
    print("train", len(train), "dev", dev.shape, "test", test.shape, "unk share dev", (dev == V - 1).mean())
    counts = np.bincount(train, minlength=V)
    print("unigram", -np.log(counts / counts.sum())[dev[:, 1:]].mean())
    for D in (0.7, 0.8, 0.9):
        for order in (2, 3, 4):
            m = KN(train, order, D)
            h, y = flatten(dev, order - 1)
            print("D", D, "order", order, "dev", -np.log(m.prob(h, y)).mean(), flush=True)
