# web

Browser demo: Piper on CPU (onnxruntime-web, WASM) + espeak-ng for phonemes.
No server-side inference.

```sh
npm install
mkdir -p model && cp ../train/out/tutur.onnx ../train/out/tutur.onnx.json model/
python3 -m http.server --bind "$(tailscale ip -4)" 8000
```
