set -eu
mkdir -p nli
for f in config.json tokenizer_config.json tokenizer.json special_tokens_map.json added_tokens.json spm.model model.safetensors; do
 curl -fsSL --retry 2 "https://huggingface.co/cross-encoder/nli-deberta-v3-small/resolve/fa2804872c3b4bd748f38c0185cc85775361e735/$f" -o "nli/$f"
done
