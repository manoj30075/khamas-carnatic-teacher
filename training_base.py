"""Offline initialization for reproducing the training recipe with a verified local base."""
from fractions import Fraction
from pathlib import Path
import os

import numpy as np
import torch
from demucs.apply import BagOfModels
from demucs.htdemucs import HTDemucs

from teacher import architecture, digest

SHA256 = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"


def pretrained_bag(name="htdemucs"):
    if name != "htdemucs" or not os.getenv("HTDEMUCS_BASE"):
        raise ValueError("Set HTDEMUCS_BASE to the official local 955717e8-8726e21a.th")
    path = Path(os.environ["HTDEMUCS_BASE"])
    if digest(path) != SHA256:
        raise ValueError("Unexpected base checkpoint SHA-256")
    # Only the pinned upstream package needs the legacy NumPy and Fraction globals.
    allowed = [HTDemucs, Fraction, np.dtype, type(np.dtype("float64")),
               (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")]
    with torch.serialization.safe_globals(allowed):
        pkg = torch.load(path, map_location="cpu", weights_only=True)
    model = architecture()
    model.load_state_dict(pkg["state"], strict=True)
    return BagOfModels([model]).eval()
