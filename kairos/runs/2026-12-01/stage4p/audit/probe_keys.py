# SPDX-License-Identifier: MIT
"""Print the structure of the Stage 4Σ validation data, meta and unit nats (no models)."""
import torch
from pathlib import Path
C = Path.home() / ".cache/kairos/stage4p"
for f in ("valid_punct.pt", "valid_punct_meta.pt", "nats_punct_next_seed0.pt"):
    d = torch.load(C / f, weights_only=False)
    print(f, {k: (tuple(v.shape), v.dtype) if torch.is_tensor(v) else (type(v).__name__, v if not isinstance(v, (list, dict)) else len(v)) for k, v in d.items()})
