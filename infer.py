import html
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

torch.set_num_threads(5)
device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("nli")
net = AutoModelForSequenceClassification.from_pretrained("nli").to(device).eval()
hypotheses = [
    "This research is about artificial intelligence.",
    "This study applies machine learning to a practical problem.",
    "This paper is about logic and reasoning.",
    "This paper involves probability or statistics.",
    "The authors are studying mathematics.",
    "The research is about software or hardware.",
    "This paper is about data and knowledge.",
    "This work presents a new algorithm.",
    "This is a theoretical result.",
    "The paper describes a real world application.",
]
d = pd.concat(
    [pd.read_csv("train.csv"), pd.read_csv("Test_fixed.csv")], ignore_index=True
)
titles = d.title.map(html.unescape).tolist()
idx = np.argsort(list(map(len, titles)))
out = []
start = time.time()
with torch.inference_mode():
    for pos in range(0, len(idx), 8):
        texts = [titles[i] for i in idx[pos : pos + 8]]
        pairs = [("Research paper: " + title, h) for title in texts for h in hypotheses]
        x = tok(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation=True,
            max_length=80,
            return_tensors="pt",
        ).to(device)
        out.append(
            net(**x).logits.reshape(len(texts), len(hypotheses), 3).cpu().numpy()
        )
        if pos % 400 == 0:
            print(pos, time.time() - start)
result = np.concatenate(out)[np.argsort(idx)]
assert np.isfinite(result).all()
np.save("inferences.npy", result)
