set -eu
mkdir -p bge/1_Pooling
for file in config.json config_sentence_transformers.json modules.json sentence_bert_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt 1_Pooling/config.json model.safetensors; do
 curl --retry 2 -fsSL "https://huggingface.co/BAAI/bge-base-en-v1.5/resolve/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a/$file" -o "bge/$file"
done
python3 embed.py bge
