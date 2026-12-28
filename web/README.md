---
title: Predigt live German ASR V7
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
models:
- Asw02/nemotron-3.5-asr-german-sermons
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
---
# Predigt live

German V7 speech recognition in your browser. Click **Modell laden** for the initial 682 MB model download. Use a recent desktop browser with WebAssembly SIMD and several GB of free memory. Choose a file or use the microphone for up to 90 seconds. Audio stays on the device. Speed depends on the CPU.

[Model and evaluation](https://huggingface.co/Asw02/nemotron-3.5-asr-german-sermons) · [Code](https://github.com/asw-02/nemotron-3.5-asr-german-sermons)

The app loads ONNX Runtime Web 1.23.2 from jsDelivr and model files from Hugging Face. The native Python benchmark timings do not apply to WebAssembly.
