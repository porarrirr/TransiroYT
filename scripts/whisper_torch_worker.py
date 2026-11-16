"""OpenAI Whisper torch implementation of the existing JSON-lines worker protocol."""
from __future__ import annotations

import base64
import json
import os
import sys
import traceback
import wave

import numpy as np
import torch
import whisper

SAMPLE_RATE = 16000
WINDOW = 30 * SAMPLE_RATE


class Runtime:
    def __init__(self, path):
        device = os.getenv("TRANSIROYT_DEVICE", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = whisper.load_model(path, device=device)
        self.fp16 = device.startswith("cuda")
        self.audio_path = self.audio = None

    def samples(self, path):
        if self.audio_path != path:
            with wave.open(path, "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                    raise ValueError("expected 16 kHz mono 16-bit PCM")
                self.audio = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768
            self.audio_path = path
        return self.audio

    def transcribe(self, samples, language, maximum=444):
        texts, complete = [], True
        for start in range(0, max(1, len(samples)), WINDOW):
            chunk = whisper.pad_or_trim(samples[start:start + WINDOW])
            mel = whisper.log_mel_spectrogram(chunk, n_mels=self.model.dims.n_mels).to(self.model.device)
            result = self.model.decode(mel, whisper.DecodingOptions(
                language=language, task="transcribe", without_timestamps=True,
                fp16=self.fp16, sample_len=maximum))
            texts.append(result.text)
            # decode() excludes the end token; hitting the cap is an incomplete take.
            complete = complete and len(result.tokens) < maximum
        return " ".join(texts).strip(), complete

    def request(self, request):
        if "pcm" in request:
            samples = np.frombuffer(base64.b64decode(request["pcm"]), dtype="<i2").astype(np.float32) / 32768
            text, complete = self.transcribe(samples, request.get("language", "ja"), request["max_tokens"])
            return {"text": text, "complete": complete}
        samples = self.samples(request["audio"])
        if "windows" in request:
            results = [self.transcribe(samples[round(a * SAMPLE_RATE):round(b * SAMPLE_RATE)], request["language"])
                       for a, b in request["windows"]]
            return {"texts": [text for text, _ in results], "complete": [done for _, done in results]}
        if "detect" in request:
            probabilities = {}
            for a, b in request["detect"]:
                chunk = whisper.pad_or_trim(samples[round(a * SAMPLE_RATE):round(b * SAMPLE_RATE)])
                mel = whisper.log_mel_spectrogram(chunk, n_mels=self.model.dims.n_mels).to(self.model.device)
                _, scores = self.model.detect_language(mel)
                for language, probability in scores.items():
                    probabilities[language] = probabilities.get(language, 0) + probability / len(request["detect"])
            ranked = sorted(probabilities.items(), key=lambda pair: -pair[1])
            return {"language": ranked[0][0], "probabilities": dict(ranked[:5])}
        if "pauses" in request:
            frames = samples[:len(samples) // 160 * 160].reshape(-1, 160)
            if not len(frames):
                return {"pauses": []}
            level = 10 * np.log10(np.square(frames).mean(axis=1) + 1e-10)
            silent = np.concatenate([[False], level < np.percentile(level, 90) - 30, [False]])
            edges = np.flatnonzero(np.diff(silent.astype(np.int8)))
            return {"pauses": [[a / 100, b / 100] for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True)
                               if (b - a) / 100 >= request["pauses"]]}
        result = self.model.transcribe(samples, language=request.get("language"), fp16=self.fp16,
                                       word_timestamps=True, condition_on_previous_text=False,
                                       hallucination_silence_threshold=2.0, verbose=None)
        return {"language": result["language"], "segments": result["segments"]}


def main():
    try:
        runtime = Runtime(os.environ["TRANSIROYT_WHISPER_MODEL"])
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
        return 1
    print(json.dumps({"ok": True, "ready": True}), flush=True)
    for line in sys.stdin:
        try:
            reply = {"ok": True, **runtime.request(json.loads(line))}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply = {"ok": False, "error": str(exc)}
        print(json.dumps(reply, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
