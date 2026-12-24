#!/usr/bin/env bash
set -eu
rev=0a71e92a985b6e1ad1828cf67ce9c459639c1dca
dir="$HOME/antigravity-runtime/nli/$rev"
mkdir -p "$dir"
cd "$dir"
for f in model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json; do
  if [[ ! -s "$f" ]]; then
    curl -fsSL --retry 2 --connect-timeout 20 --max-time 480 -o "$f.part" "https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/resolve/$rev/$f"
    mv "$f.part" "$f"
  fi
  du -h "$f"
done
