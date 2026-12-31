#!/usr/bin/env bash
# Downloads what the demo needs but the repository doesn't store: the model and ONNX Runtime Web.
#   bash demo/get_files.sh && python -m http.server -d demo      then open http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"
ORT=1.31.1
MODEL_URL=https://github.com/MahmoudOsama20/clothes-segmentation/releases/download/v1.2/clothes.onnx
MODEL_SHA=7773397735e00d9bfd0b80d1d311d5b7f2b85a78f7ed4732f27b31175f091a6a

mkdir -p model ort
if [ ! -f model/clothes.onnx ]; then curl -fL -o model/clothes.onnx "$MODEL_URL"; fi
echo "$MODEL_SHA  model/clothes.onnx" | sha256sum -c -

curl -fsSL "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-$ORT.tgz" | tar -xz -C ort --strip-components=2 \
  package/dist/ort.wasm.min.mjs \
  package/dist/ort-wasm-simd-threaded.mjs package/dist/ort-wasm-simd-threaded.wasm
ls -l model ort
