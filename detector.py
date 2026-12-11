import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


MODEL_ID = "saksara/ai-text-detector-onnx"
MODEL_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "onnx/model_quantized.onnx",
    "onnx/model_quantized.onnx_data-000",
    "onnx/model_quantized.onnx_data-001",
    "onnx/model_quantized.onnx_data-002",
    "onnx/model_quantized.onnx_data-003",
    "onnx/model_quantized.onnx_data-004",
]


class DetectorError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_detector():
    try:
        paths = {
            filename: hf_hub_download(
                repo_id=MODEL_ID,
                filename=filename,
            )
            for filename in MODEL_FILES
        }

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            use_fast=True,
        )

        session = ort.InferenceSession(
            paths["onnx/model_quantized.onnx"],
            providers=["CPUExecutionProvider"],
        )

        with open(paths["config.json"], encoding="utf-8") as file:
            config = json.load(file)

        id2label = config.get("id2label", {"0": "Human", "1": "ChatGPT"})
        labels = {
            int(index): str(label).lower()
            for index, label in id2label.items()
        }

        input_names = {item.name for item in session.get_inputs()}
        return tokenizer, session, labels, input_names

    except Exception as exc:
        raise DetectorError(
            "Could not download or load the detector model. "
            "The first run needs an internet connection and several hundred MB "
            f"of storage. Details: {exc}"
        ) from exc


def softmax(values):
    values = np.asarray(values, dtype=np.float64)
    values = values - np.max(values)
    exp_values = np.exp(values)
    return exp_values / exp_values.sum()


class AIDetector:
    def __init__(self):
        self.tokenizer, self.session, self.labels, self.input_names = load_detector()

    def predict(self, text: str) -> dict:
        if not text or not text.strip():
            raise ValueError("Cannot analyze an empty text segment.")

        try:
            encoded = self.tokenizer(
                text,
                return_tensors="np",
                truncation=True,
                max_length=512,
                padding="max_length",
            )

            model_inputs = {
                name: encoded[name].astype(np.int64)
                for name in self.input_names
                if name in encoded
            }

            outputs = self.session.run(None, model_inputs)
            logits = np.asarray(outputs[0]).reshape(-1)
            probabilities = softmax(logits)

            ai_score = None
            human_score = None

            for index, score in enumerate(probabilities):
                label = self.labels.get(index, "").lower()
                if "chatgpt" in label or "ai" in label or "generated" in label:
                    ai_score = float(score)
                elif "human" in label:
                    human_score = float(score)

            if ai_score is None or human_score is None:
                raise DetectorError(
                    f"Unexpected model label mapping: {self.labels}. "
                    "Check the model configuration before interpreting results."
                )

            return {
                "ai_score": ai_score,
                "human_score": human_score,
            }

        except DetectorError:
            raise
        except Exception as exc:
            raise DetectorError(f"Prediction failed: {exc}") from exc
