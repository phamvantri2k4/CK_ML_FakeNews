from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import joblib
import torch
from flask import Flask, render_template, request, send_from_directory
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UI_ROOT = Path(__file__).resolve().parent
IMAGE_DIR = UI_ROOT / "image"


def find_model_root() -> Path:
    env_model_root = os.getenv("MODEL_ROOT")
    candidates: list[Path] = []
    if env_model_root:
        candidates.append(Path(env_model_root))

    candidates.extend(
        [
            PROJECT_ROOT / "train_model" / "all_models",
            PROJECT_ROOT / "all_models",
            Path.cwd() / "train_model" / "all_models",
            Path.cwd() / "all_models",
        ]
    )

    for path in candidates:
        if (path / "manifest.json").exists():
            return path

    raise FileNotFoundError(
        "Cannot find manifest.json. Set MODEL_ROOT or check train_model/all_models."
    )


MODEL_ROOT = find_model_root()


def resolve_artifact_path(raw_path: str) -> Path:
    artifact = Path(raw_path)
    if artifact.is_absolute() and artifact.exists():
        return artifact

    candidates = [
        MODEL_ROOT / artifact,
        MODEL_ROOT / artifact.name,
        MODEL_ROOT.parent / artifact,
        PROJECT_ROOT / artifact,
        Path.cwd() / artifact,
    ]
    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(f"Cannot find model artifact: {raw_path}")


def load_manifest() -> list[dict[str, str]]:
    manifest_path = MODEL_ROOT / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    normalized: list[dict[str, str]] = []
    for item in data.get("models", []):
        name = str(item.get("name", "")).strip()
        model_type = str(item.get("type", "")).strip()
        path = str(item.get("path", "")).strip()
        if not name or not model_type or not path:
            continue
        resolved = resolve_artifact_path(path)
        normalized.append({"name": name, "type": model_type, "path": str(resolved)})
    return normalized


MODELS = load_manifest()
MODEL_BY_NAME = {m["name"]: m for m in MODELS}

LABEL_MAP = {
    "0": "Tin gi\u1ea3",
    "1": "Tin th\u1eadt",
    "label_0": "Tin gi\u1ea3",
    "label_1": "Tin th\u1eadt",
    "fake": "Tin gi\u1ea3",
    "real": "Tin th\u1eadt",
    "false": "Tin gi\u1ea3",
    "true": "Tin th\u1eadt",
}

REAL_LABEL_KEYS = {"1", "label_1", "real", "true"}
FAKE_LABEL_KEYS = {"0", "label_0", "fake", "false"}

MODEL_NAME_MAP = {
    "BERT": "BERT",
    "SVM": "SVM",
    "RandomForest": "Random Forest",
    "NaiveBayes": "Naive Bayes",
}


_SKLEARN_CACHE: dict[str, dict[str, Any]] = {}
_BERT_CACHE: dict[str, tuple[AutoTokenizer, AutoModelForSequenceClassification]] = {}


def normalize_label_key(value: Any) -> str:
    return str(value).strip().lower()


def to_display_label(value: Any) -> str:
    key = normalize_label_key(value)
    return LABEL_MAP.get(key, str(value))


def to_label_class(value: Any) -> str:
    key = normalize_label_key(value)
    if key in REAL_LABEL_KEYS:
        return "real"
    if key in FAKE_LABEL_KEYS:
        return "fake"
    return "unknown"


def to_display_model_name(value: str) -> str:
    if value in MODEL_NAME_MAP:
        return MODEL_NAME_MAP[value]
    if value.isupper():
        return value
    return re.sub(r"(?<!^)([A-Z])", r" \1", value).strip()


def pick_background_image_name() -> str | None:
    if not IMAGE_DIR.exists():
        return None
    candidates = sorted(
        p.name
        for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif"}
    )
    return candidates[0] if candidates else None


def get_sklearn_bundle(path: str) -> dict[str, Any]:
    if path not in _SKLEARN_CACHE:
        bundle = joblib.load(path)
        if not isinstance(bundle, dict):
            raise ValueError(f"Invalid sklearn bundle format: {path}")
        if "model" not in bundle or "vectorizer" not in bundle:
            raise ValueError(f"Bundle missing model/vectorizer: {path}")
        _SKLEARN_CACHE[path] = bundle
    return _SKLEARN_CACHE[path]


def get_bert_assets(path: str) -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    if path not in _BERT_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        model.eval()
        _BERT_CACHE[path] = (tokenizer, model)
    return _BERT_CACHE[path]


def warm_up_models(preload_bert: bool = True) -> None:
    for item in MODELS:
        try:
            if item["type"] == "transformer":
                if preload_bert:
                    get_bert_assets(item["path"])
            else:
                get_sklearn_bundle(item["path"])
        except Exception as ex:
            print(f"[warmup] Failed to preload {item['name']}: {ex}")


def predict_with_sklearn(model_path: str, text: str) -> dict[str, Any]:
    bundle = get_sklearn_bundle(model_path)
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]

    features = vectorizer.transform([text])
    prediction = str(model.predict(features)[0])

    probabilities: dict[str, float] = {}
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        classes = getattr(model, "classes_", list(range(len(proba))))
        probabilities = {str(cls): float(p) for cls, p in zip(classes, proba)}
        confidence = float(max(proba))

    return {
        "label": prediction,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def predict_with_bert(model_path: str, text: str) -> dict[str, Any]:
    tokenizer, model = get_bert_assets(model_path)
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256,
    )

    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        pred_idx = int(torch.argmax(logits, dim=-1).item())

    id2label = getattr(model.config, "id2label", None) or {}
    labels = [str(id2label.get(i, id2label.get(str(i), i))) for i in range(len(probs))]
    prediction = str(id2label.get(pred_idx, id2label.get(str(pred_idx), pred_idx)))
    probabilities = {labels[i]: float(probs[i]) for i in range(len(probs))}

    return {
        "label": prediction,
        "confidence": float(max(probs)),
        "probabilities": probabilities,
    }


def predict_text(model_name: str, text: str) -> dict[str, Any]:
    if model_name not in MODEL_BY_NAME:
        raise ValueError("Invalid model selected.")

    model_item = MODEL_BY_NAME[model_name]
    started_at = time.perf_counter()
    if model_item["type"] == "transformer":
        raw_result = predict_with_bert(model_item["path"], text)
    else:
        raw_result = predict_with_sklearn(model_item["path"], text)
    elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)

    sorted_probabilities = sorted(
        raw_result["probabilities"].items(), key=lambda x: x[1], reverse=True
    )
    probability_rows = [
        {
            "label": to_display_label(label),
            "probability": round(prob, 6),
            "percent": round(prob * 100, 2),
        }
        for label, prob in sorted_probabilities
    ]

    return {
        "model_name": model_name,
        "model_display": to_display_model_name(model_name),
        "label": to_display_label(raw_result["label"]),
        "label_class": to_label_class(raw_result["label"]),
        "confidence": raw_result["confidence"],
        "probability_rows": probability_rows,
        "elapsed_ms": elapsed_ms,
    }


app = Flask(__name__)
BG_IMAGE_NAME = pick_background_image_name()


@app.route("/image/<path:filename>")
def image_file(filename: str):
    return send_from_directory(IMAGE_DIR, filename)


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    selected_model = MODELS[0]["name"] if MODELS else ""
    model_options = [
        {
            "value": m["name"],
            "display": to_display_model_name(m["name"]),
        }
        for m in MODELS
    ]
    text = ""
    result = None
    error = None

    if request.method == "POST":
        selected_model = request.form.get("model_name", "").strip()
        text = request.form.get("text", "").strip()

        if not text:
            error = "Please enter text before prediction."
        elif selected_model not in MODEL_BY_NAME:
            error = "Selected model is invalid."
        else:
            try:
                result = predict_text(selected_model, text)
            except Exception as ex:
                error = f"Prediction error: {ex}"

    return render_template(
        "index.html",
        models=model_options,
        selected_model=selected_model,
        text=text,
        result=result,
        error=error,
        bg_image_url=(f"/image/{BG_IMAGE_NAME}" if BG_IMAGE_NAME else None),
    )


if __name__ == "__main__":
    debug_enabled = os.getenv("FLASK_DEBUG", "0") == "1"
    should_warm_up = (not debug_enabled) or os.getenv("WERKZEUG_RUN_MAIN") == "true"

    if should_warm_up:
        preload_bert = os.getenv("PRELOAD_BERT", "1") == "1"
        warm_up_models(preload_bert=preload_bert)

    app.run(host="127.0.0.1", port=5000, debug=debug_enabled)
