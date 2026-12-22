import html
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(5)
d = pd.concat([pd.read_csv("train.csv"), pd.read_csv("Test_fixed.csv")])
for name in sys.argv[1:]:
    model = SentenceTransformer(
        name,
        device="cpu",
        revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
        if name.startswith("sentence-transformers/")
        else None,
    )
    np.save(
        name.split("/")[-1] + ".npy",
        model.encode(
            d.title.map(html.unescape).tolist(),
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
    )
