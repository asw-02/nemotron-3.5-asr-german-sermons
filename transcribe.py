"""Run German V7 locally with 16 kHz mono float32 audio."""
import os
import wave
import argparse
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

MODEL = "Asw02/nemotron-3.5-asr-german-sermons"


def load_model():
    if not os.getenv("V7_MODEL_DIR"):
        from huggingface_hub import snapshot_download
        os.environ["V7_MODEL_DIR"] = snapshot_download(
            MODEL, revision=os.environ.get("V7_REVISION", "main"),
            allow_patterns=["int8/*.onnx", "frontend.npz", "tokenizer.model"],
        )
    from multi import ASR
    from search8 import Search
    folder = Path(os.environ["V7_MODEL_DIR"]) / "int8"
    engine = ASR(folder, threads=2)
    engine.head = Search(folder, width=3, threshold=4, blank_bias=-0.35, threads=2)
    engine.reset()
    return engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    with wave.open(args.wav) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            parser.error("Expected mono PCM16 WAV at 16 kHz")
        engine = load_model()
        previous = ""
        while data := f.readframes(320):
            text = engine.feed(np.frombuffer(data, "<i2").astype("float32") / 32768)
            if args.partial and text != previous:
                print(text, flush=True)
            previous = text
        print(engine.feed(np.empty(0, dtype="float32"), final=True))


if __name__ == "__main__":
    main()
