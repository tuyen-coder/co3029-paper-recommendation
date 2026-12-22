import html
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("qwen", padding_side="left")
model = (
    AutoModel.from_pretrained(
        "qwen",
        dtype=torch.float16 if dev == "mps" else torch.float32,
        attn_implementation="eager",
    )
    .to(dev)
    .eval()
)
d = pd.concat(
    [pd.read_csv("train.csv"), pd.read_csv("Test_fixed.csv")], ignore_index=True
)
titles = d.title.map(html.unescape).tolist()


def encode(texts, file):
    idx = np.argsort(list(map(len, texts)))
    out = []
    with torch.inference_mode():
        for start in range(0, len(idx), 48):
            inputs = tok(
                [texts[i] for i in idx[start : start + 48]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(dev)
            h = model(**inputs, use_cache=False).last_hidden_state[:, -1, :].float()
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
            if start % 480 == 0:
                print(file, start)
    result = np.concatenate(out)[np.argsort(idx)]
    assert np.isfinite(result).all()
    np.save(file, result)


encode(titles, "qtitle.npy")
text = Path("anchors.py").read_text().split('"""')[1].splitlines()
encode(
    [
        "Instruct: Given a research interest, retrieve scientific papers on this topic.\nQuery: "
        + s
        for s in text
    ],
    "qtopics.npy",
)
