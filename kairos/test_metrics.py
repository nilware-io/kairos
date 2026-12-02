# SPDX-License-Identifier: MIT
"""Run: python test_metrics.py"""

import math

import torch

from metrics import orthonormality
from stories import STORIES, split_words, units_to_words

# orthonormal columns -> zero error
r = orthonormality(torch.eye(8)[:, :5], list("abcde"))
assert r["total_error"] < 1e-12 and r["abs_cos_max"] < 1e-12 and r["norm_error_from_unit"] < 1e-12

# scaling columns changes the norms, not the Gram values
torch.manual_seed(0)
K = torch.randn(16, 5, dtype=torch.float64)
a, b = orthonormality(K, list("abcde")), orthonormality(K * torch.tensor([1., 2, 3, 4, 5]), list("abcde"))
assert abs(a["total_error"] - b["total_error"]) < 1e-12 and b["norm_relative_spread"] > a["norm_relative_spread"]
# C00.3: total_error = sqrt((k-1)/k) * offdiag_rms
assert abs(a["total_error"] - math.sqrt(4 / 5) * a["offdiag_rms"]) < 1e-12
# two identical columns: cos = 1
assert abs(orthonormality(torch.ones(4, 2), ["x", "y"])["abs_cos_max"] - 1) < 1e-12
# zero column is flagged, not divided
z = orthonormality(torch.tensor([[1., 0.], [0., 0.]]), ["x", "zero"])
assert z["invalid_columns"] == ["zero"] and z["total_error"] is None
assert orthonormality(torch.ones(4, 1), ["x"])["not_applicable"] == "k < 2"

# stories: pauses 0/1/2/0/1, flagged words It / The, Everyone / and
flagged = []
for _, _, body in STORIES:
    text, spans, flags = split_words(body)
    assert "[" not in text and len(spans) == len(flags) == len(text.split())
    assert all(text[s:e] == w for (s, e), w in zip(spans, text.split()))
    flagged.append([text[s:e] for (s, e), f in zip(spans, flags) if f])
assert flagged == [[], ["It"], ["The", "Everyone"], [], ["and"]], flagged

# unit -> word mapping, offsets with and without the leading space
text, spans, _ = split_words("Tom has a ball.")
assert units_to_words([(0, 3), (3, 7), (7, 9), (9, 14), (14, 15)], spans) == [0, 1, 2, 3, 3]
assert units_to_words([(0, 3), (4, 7), (8, 9), (10, 14), (14, 15)], spans) == [0, 1, 2, 3, 3]
print("ok")
