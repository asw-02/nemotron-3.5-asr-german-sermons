---
title: Predigt live German ASR V7
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
hf_oauth: true
hf_oauth_expiration_minutes: 60
hf_oauth_scopes:
- gated-repos
app_file: index.html
models:
- Asw02/nemotron-3.5-asr-german-sermons
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
---
# Predigt live

German V7 speech recognition in your browser. Request manual access on the model page. After approval, sign in with Hugging Face to load the 682 MB weights, or select all three downloaded INT8 ONNX files together. Use a recent desktop browser with WebAssembly SIMD and several GB of free memory. Choose a file or use the microphone for up to 90 seconds. Audio stays on the device. Speed depends on the CPU.

[Model and evaluation](https://huggingface.co/Asw02/nemotron-3.5-asr-german-sermons) · [Code](https://github.com/asw-02/nemotron-3.5-asr-german-sermons)

The app loads ONNX Runtime Web 1.23.2 from jsDelivr and model files from Hugging Face. The native Python benchmark timings do not apply to WebAssembly.
