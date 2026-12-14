"""Small synthetic tables for the tests (no data file, no network)."""
import numpy as np
import pandas as pd

_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def synthetic_pairs(n=240, seed=0):
    """Positives contain the reverse complement of miRNA positions 1-8; negatives are random."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        mirna = "".join(rng.choice(list("ACGT"), rng.integers(18, 25)))
        target = "".join(rng.choice(list("ACGT"), 50))
        if i % 2:
            start = rng.integers(0, 42)
            target = target[:start] + mirna[:8].translate(_COMPLEMENT)[::-1] + target[start + 8:]
        rows.append({"sample_id": f"train_{i}", "mirna": mirna, "target": target, "label": i % 2})
    return pd.DataFrame(rows)
