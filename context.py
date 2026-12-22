import html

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
idx = np.argsort(list(map(len, titles)))
out = []

with torch.inference_mode():
    for start in range(0, len(idx), 48):
        inputs = tok(
            [titles[i] for i in idx[start : start + 48]],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(dev)
        states = model(
            **inputs, use_cache=False, output_hidden_states=True
        ).hidden_states
        mask = inputs.attention_mask
        features = []
        for n in [24, 28]:
            h = states[n].float()
            features.append(
                torch.nn.functional.normalize((h * mask.unsqueeze(-1)).sum(1), dim=-1)
            )
        out.append(torch.stack(features, 1).cpu().numpy())
np.save("context.npy", np.concatenate(out)[np.argsort(idx)].transpose(1, 0, 2))
