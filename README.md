# German Sermons · Nemotron 3.5 ASR V7

[Live demo](https://huggingface.co/spaces/Asw02/nemotron-3.5-asr-german-sermons) · [Python inference and setup](https://github.com/asw-02/nemotron-3.5-asr-german-sermons)

Deutschsprachige Spracherkennung für Predigten und Bibellesungen. Die Demo zeigt veränderliche Zwischentexte. Bitte prüfe Namen, Bibelstellen und Verneinungen am Originalton.

An independent German fine-tune of [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) for sermon captions. Input is mono 16 kHz audio. The CPU runner uses 560 ms chunks, de-DE, beam width 3, threshold 4 and blank bias −0.35.

## Get started

[Request access](https://huggingface.co/Asw02/nemotron-3.5-asr-german-sermons) first. After manual approval, use a read token with access to the model for the Python runner.

~~~bash
git clone https://github.com/asw-02/nemotron-3.5-asr-german-sermons.git
cd nemotron-3.5-asr-german-sermons
python -m pip install -r requirements.txt
hf auth login
python transcribe.py recording.wav
~~~

Use Python 3.11 and mono 16-bit PCM WAV at 16 kHz. The runner downloads only the CPU files. Predigt-DE.nemo is the full checkpoint for NeMo users. The ONNX export uses dynamic QUInt8 quantization. The model repository includes SHA256SUMS.txt.

## Training and evaluation

Successive adaptation on German sermons and Bible readings. V7 continued from V6 with the top six encoder layers and RNN-T head trainable. Its training pool contained 2,502 clips (13.55 hours, including about one hour of Bible readings). Most labels were automatic. The underlying recordings and transcripts are private and excluded from this release.

Twelve continuous ten-minute recordings, six speakers, 16,144 reference words. Three speakers also occur in training. Recordings were held out. The same INT8 decoder configuration was used for both models. Each stream was reset only at recording boundaries.

| Model | Raw WER | WER after removing standalone äh and ähm |
|---|---:|---:|
| Original | 10.38% | 9.76% |
| V7 | 8.46% | 7.03% |

WER ignores case and punctuation. Automatic Astra references omit those fillers and lack full human verification. These are internal replay measurements. Estimated median stable-word delay was 0.72 s for V7 across 13,026 matched words using independent CTC timestamps, excluding network, microphone and display. Performance varies with hardware, room acoustics and speakers. Other languages were not evaluated. Review the audio before quoting output.

## Attribution

See [NOTICE](./NOTICE) for upstream revisions and [LICENSE](./LICENSE) for OpenMDW-1.1.

## Browser demo

The [free Hugging Face Space](https://huggingface.co/spaces/Asw02/nemotron-3.5-asr-german-sermons) runs the INT8 model on your device. Sign in after approval, or select the three downloaded INT8 ONNX files together. Then choose a recording or start the microphone. The first download is about 682 MB. Use a recent desktop browser with WebAssembly SIMD and several GB of available memory. Audio stays in the browser. The Space loads ONNX Runtime Web 1.23.2 from jsDelivr. The benchmark above used native Python. WebAssembly speed and output can differ.

To serve the browser version locally, run `python -m http.server 8000 --bind 127.0.0.1 --directory web` and visit http://127.0.0.1:8000. Use the local file picker there. OAuth is available on the hosted Space.

## Local Python demo

After installing the requirements, run `python app.py` and open http://localhost:7860. Allow microphone access or select an audio file. This single-session demo accepts up to 90 seconds of audio. The standalone WAV command has no demo duration limit. For private audio run locally. The web interface sends audio to its server for inference.

## Streaming API

~~~python
import numpy as np
from transcribe import load_model

engine = load_model()
# Replace the silence below with 16 kHz mono float32 microphone chunks.
for chunk in [np.zeros(320, dtype=np.float32) for _ in range(100)]:
    partial = engine.feed(chunk)
print(engine.feed(np.empty(0, dtype=np.float32), final=True))
engine.reset()
~~~

Use one engine per stream or serialize sessions. Set V7_MODEL_DIR to the local model folder for offline inference. Set V7_REVISION to pin a Hugging Face model commit when downloading.
