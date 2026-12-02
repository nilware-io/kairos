# SPDX-License-Identifier: MIT
"""Orthonormality of a set of concept vectors (prototypo.md 82-92, C00 eq. 1-3)."""

import math

import torch

ZERO_NORM = 1e-12


def orthonormality(K, names):
    """K is d x k, one column per concept. Returns a JSON-ready dict.

    Columns are normalised first, then the Gram matrix is formed (C00.1).
    A column with negligible norm is reported as invalid, never divided,
    and makes the Gram-based values not applicable.
    """
    K = K.to(torch.float64)
    d, k = K.shape
    if k > d:
        raise ValueError(f"k={k} > d={d}")
    norms = K.norm(dim=0)
    invalid = [names[j] for j in range(k) if norms[j] < ZERO_NORM]
    mean = norms.mean().item()
    out = {
        "d": d, "k": k, "concepts": list(names),
        "norms": dict(zip(names, norms.tolist())),
        "norm_mean": mean,
        # C00.2: relative spread of the norms, and distance of the norms from 1
        "norm_relative_spread": (norms - mean).pow(2).mean().sqrt().item() / mean if mean > 0 else None,
        "norm_error_from_unit": (norms - 1).pow(2).mean().sqrt().item(),
        "invalid_columns": invalid,
    }
    if invalid or k < 2:
        out.update(gram=None, abs_cos_mean=None, abs_cos_max=None,
                   offdiag_rms=None, total_error=None,
                   not_applicable="zero-norm column" if invalid else "k < 2")
        return out
    G = (K / norms).T @ (K / norms)
    off = G - torch.diag(torch.diag(G))
    out.update(
        gram=G.tolist(),
        abs_cos_mean=off.abs().sum().item() / (k * (k - 1)),
        abs_cos_max=off.abs().max().item(),
        offdiag_rms=math.sqrt(off.pow(2).sum().item() / (k * (k - 1))),
        # C00.3: ||G_hat - I||_F / k
        total_error=(G - torch.eye(k, dtype=G.dtype)).norm().item() / k,
    )
    return out
