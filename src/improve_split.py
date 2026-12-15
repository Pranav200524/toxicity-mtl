import numpy as np
from collections import defaultdict
def make_split(D0, seed):
    if seed == 0: return D0["split"]
    rng = np.random.RandomState(seed); n = len(D0["smiles"]); g = defaultdict(list)
    for i, s in enumerate(D0["scaf"]): g[s].append(i)
    groups = list(g.values()); big = [x for x in groups if len(x) > 0.005 * n]; small = [x for x in groups if len(x) <= 0.005 * n]
    rng.shuffle(big); rng.shuffle(small); tr, va, te = [], [], []
    for x in big + small:
        if len(tr) + len(x) <= 0.8 * n: tr += x
        elif len(va) + len(x) <= 0.1 * n: va += x
        else: te += x
    return {"train": tr, "val": va, "test": te}
