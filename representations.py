import html

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(4)
device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("nli")
net = AutoModel.from_pretrained("nli").to(device).eval()
d = pd.concat(
    [pd.read_csv("train.csv"), pd.read_csv("Test_fixed.csv")], ignore_index=True
)
titles = d.title.map(html.unescape).tolist()
idx = np.argsort(list(map(len, titles)))
out = []
with torch.inference_mode():
    for pos in range(0, len(idx), 48):
        texts = [titles[i] for i in idx[pos : pos + 48]]
        x = tok(
            texts, padding=True, truncation=True, max_length=96, return_tensors="pt"
        ).to(device)
        h = net(**x, output_hidden_states=True).hidden_states
        mask = x.attention_mask.unsqueeze(-1)
        z = [
            torch.nn.functional.normalize((h[i] * mask).sum(1), dim=-1)
            for i in [2, 4, 6]
        ]
        z.append(torch.nn.functional.normalize(h[-1][:, 0], dim=-1))
        out.append(torch.stack(z, 1).cpu().numpy())
result = np.concatenate(out)[np.argsort(idx)]
assert np.isfinite(result).all()
np.save("representations.npy", result[:, :2].transpose(1, 0, 2))
