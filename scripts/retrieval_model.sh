#!/bin/sh
# Fetch the two public MiniLM artifacts; the runner verifies their hashes.
set -eu
dir="${1:?Usage: sh scripts/retrieval_model.sh MODEL_DIR}"
mkdir -p "$dir"
base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
for remote in tokenizer.json onnx/model_quint8_avx2.onnx; do
    file="$dir/${remote##*/}"
    curl -fsSL --retry 2 "$base/$remote" -o "$file.part"
    mv "$file.part" "$file"
done
