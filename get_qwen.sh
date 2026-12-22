set -eu
mkdir -p qwen
for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
 curl --retry 2 -fsSL "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/$file" -o "qwen/$file"
done
python3 -u qwen_embed.py
