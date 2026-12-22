# CO3029 · Personalized research paper recommendation

The final model for [Assignment Data Mining 261](https://www.kaggle.com/competitions/assignment-data-mining-261) recommends 358 of 596 papers. It assigns those papers distinct priorities from 10 down to 0.5 and assigns the other 238 zero.

**Run [main.py](main.py) through [reproduce.sh](reproduce.sh).** The script checks all 13 input hashes, fits the models, evaluates them on paired splits and verifies the final CSV against [the original SHA-256](output.sha256).

## Reproduce the selected submission

Use Python 3.13, Bash, unzip and shasum. The cached run took about 13 seconds on an 8-core Mac with 16 GB of memory, excluding installation. No GPU or model downloads are needed for this run.

1. Download the original competition ZIP from [Kaggle Data](https://www.kaggle.com/competitions/assignment-data-mining-261/data) with an authorized account.
2. Obtain **reproduction_inputs.zip** privately from the team. It contains the fixed Semantic Scholar snapshot and nine feature arrays. Keep these files separate from Git. The arrays follow the original training rows followed by the test rows where applicable. Preserve row order and CSV line endings.
3. From the repository root, with both archives in Downloads, run the following commands.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
unzip "$HOME/Downloads/assignment-data-mining-261.zip" train.csv Test_fixed.csv Submission.csv
unzip "$HOME/Downloads/reproduction_inputs.zip"
bash reproduce.sh
```

A successful run ends with `predictions.csv: OK`. The other output, `validation.csv`, contains protocol, seed, fold, relevance Q, coverage R and their harmonic mean. Both files are overwritten on each run. The code also compares the full-data predictions with direct ridge solves. If a hash check fails, verify the input versions and numeric environment before using the output.

## How the model works

The training target for ranking is (rating − 1) / 4. Two kernel ridge regressions use a regularization penalty of 13.

1. **Selection.** The first model combines title words and character sequences, authors, publication metadata, topic similarities, readability, abstracts and pretrained text features. It adds a separate year effect for papers with the DOI prefix `10.1109/cavs` within CAV. The top 60% qualify.
2. **Reading order.** The second model adds similarities from centered, normalized DeBERTa title representations at layers 2 and 4. It reorders the selected papers without changing membership.

[features.py](features.py) loads the inputs and builds lexical, topic and metadata features. [kernels.py](kernels.py) combines similarity matrices for selection and ranking. [main.py](main.py) fits both regressions, writes predictions and runs the validation protocols.

Feature preprocessing uses unlabeled test metadata along with training metadata, including for vocabulary and centering. This is a transductive evaluation. Semantic Scholar Graph records were matched by paper ID, URL or DOI and filtered at a normalized title similarity of 0.8. The snapshot covers 3,048 keys and yields 1,857 usable abstracts and 2,534 SPECTER vectors. A new API lookup may change the results.

## Validation

| Protocol | Scores | Mean score |
|---|---:|---:|
| Venue and year | 200 | 0.641832 |
| Venue | 200 | 0.633095 |
| Blocked | 90 | 0.631531 |
| Cross-fit | 80 | 0.644756 |

- **Matched draws** use seeds 51000–51099. Each draw holds out 596 papers matching test composition. Selection runs once on all 596 before scoring two shuffled halves of 298.
- **Blocked folds** use seeds 52000–52014 and six folds grouped by integer ID divided by 12, restricted to training IDs at or above the smallest test ID.
- **Cross-fit** uses ten folds on non-ICLP papers with seeds 53000–53039 and matched draws with seeds 54000–54039. Each prediction excludes its own label, but other scored papers can appear in its training fold.

The cutoff is 60% throughout. Development reused training papers and public leaderboard feedback. The validation draws overlap, so their scores are correlated.

## Optional feature rebuild

Keep the three CSVs and the original `s2_papers.json` from the private bundle. To regenerate the nine arrays, use the full environment below. The scripts download the pinned MiniLM, BGE, Qwen3 and DeBERTa checkpoints from Hugging Face. This step requires network access and takes longer than the cached run.

```bash
python -m pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1
python3 embed.py sentence-transformers/all-MiniLM-L6-v2
bash get_model.sh
python3 anchors.py
bash get_qwen.sh
python3 reading.py
python3 context.py
bash get_nli.sh
python3 infer.py
python3 representations.py
python3 main.py
shasum -a 256 -c output.sha256
```

Different CPU and Apple MPS backends can change floating-point features and close ranks. Use the original private bundle for exact reproduction. The repository excludes competition data, predictions, caches and model weights.
