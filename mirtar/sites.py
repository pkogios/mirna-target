"""Which target sites are "the same site"? Used for site-grouped cross-validation.

The same 50-nt site occurs in many rows of the training file, as a positive for one
miRNA and as a negative for others. A model that recognises the site can then score
well without learning the pairing. To measure this, folds must keep similar sites on
one side only.

The similarity rule and the code are adapted from Vasilis Karouanas'
``src/grouped_cv.py`` (repository vasiliskarouanas/miRNA-target-pairs), so that both
members of the team group sites in exactly the same way:

    two sites are similar when they can be laid on each other WITHOUT gaps, shifted by
    at most MAX_SHIFT nt, with an overlap of at least MIN_OVERLAP nt, and MORE than
    IDENTITY of the overlapping positions are the same letter. Similarity is passed on
    along chains (A~B and B~C: A, B and C are one group).

IDENTITY = 0.90 follows the miRBench paper (as read by Vasilis); MAX_SHIFT and
MIN_OVERLAP are his choices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

IDENTITY = 0.90
MAX_SHIFT = 5
MIN_OVERLAP = 45

_LETTER_CODES = np.full(256, -1, dtype=np.int16)
for _code, _letter in enumerate("ACGT"):
    _LETTER_CODES[ord(_letter)] = _code


def one_hot(sequences) -> np.ndarray:
    """Array (sequences, length, 4) of 0/1. Same length for all, letters A/C/G/T only."""
    sequences = list(sequences)
    if not sequences:
        raise ValueError("no sequences")
    lengths = {len(s) for s in sequences}
    if len(lengths) != 1:
        raise ValueError(f"the sequences must all have the same length, found {sorted(lengths)}")
    length = lengths.pop()
    codes = _LETTER_CODES[np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)]
    if (codes < 0).any():
        raise ValueError("the sequences must have only the letters A, C, G, T")
    codes = codes.reshape(len(sequences), length)
    table = np.zeros((len(sequences), length, 4), dtype=np.float32)
    table[np.arange(len(sequences))[:, None], np.arange(length)[None, :], codes] = 1
    return table


def similar_sites(sites_a, sites_b, max_shift: int = MAX_SHIFT, min_overlap: int = MIN_OVERLAP,
                  identity: float = IDENTITY) -> np.ndarray:
    """Boolean matrix: [i, j] is True when site i of ``sites_a`` is similar to site j of ``sites_b``."""
    a, b = one_hot(sites_a), one_hot(sites_b)
    length = a.shape[1]
    if b.shape[1] != length:
        raise ValueError(f"the two lists have different site lengths: {length} and {b.shape[1]}")
    if min_overlap > length:
        raise ValueError(f"min_overlap {min_overlap} is longer than the sites ({length} nt)")
    result = np.zeros((len(a), len(b)), dtype=bool)
    for shift in range(max_shift + 1):
        overlap = length - shift
        if overlap < min_overlap:
            break
        needed = np.floor(identity * overlap + 1e-9) + 1        # MORE than identity * overlap
        placements = [(slice(shift, None), slice(0, overlap))]
        if shift:
            placements.append((slice(0, overlap), slice(shift, None)))
        for a_part, b_part in placements:
            equal = a[:, a_part, :].reshape(len(a), -1) @ b[:, b_part, :].reshape(len(b), -1).T
            result |= equal >= needed
    return result


def site_group_ids(sites) -> pd.Series:
    """Group number per row; similar sites (also through a chain) share a number.

    Numbers follow the sorted sequences, so they do not depend on the order of the rows.
    """
    sites = pd.Series(sites).reset_index(drop=True)
    different = np.array(sorted(set(sites)))
    _, component = connected_components(csr_matrix(similar_sites(different, different)), directed=False)
    first = pd.Series(np.arange(len(different))).groupby(component).transform("min").to_numpy()
    number = np.unique(first, return_inverse=True)[1]
    return sites.map(dict(zip(different, number))).astype(int)


def site_seen(sites, reference_sites, definition: str = "similar") -> np.ndarray:
    """For each site: does it (``exact``) or a similar site (``similar``) occur in ``reference_sites``?"""
    sites = pd.Series(sites).reset_index(drop=True)
    if definition == "exact":
        return sites.isin(set(reference_sites)).to_numpy()
    if definition != "similar":
        raise ValueError(f"unknown definition {definition!r}, expected 'similar' or 'exact'")
    different = np.array(sorted(set(sites)))
    reference = np.array(sorted(set(reference_sites)))
    seen = dict(zip(different, similar_sites(different, reference).any(axis=1)))
    return sites.map(seen).to_numpy(dtype=bool)
