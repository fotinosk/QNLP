import os
import random

import numpy as np
import torch


def set_seed(seed=None):
    """
    Set the random seed for reproducibility.

    `seed=None` reads `QNLP_SEED` from the environment, defaulting to 42 (the
    value DisCoCLIP's configs use). Every pipeline calls `set_seed()` with no
    argument, so this is what makes multi-seed runs possible at all -- before
    it, every "seed" was 42 and repeated runs were identical.
    """
    if seed is None:
        seed = int(os.environ.get("QNLP_SEED", 42))
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    elif torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    return seed
