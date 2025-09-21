"""Runtime loader for the fine-tuned SciBERT classifiers (self-contained)."""

from __future__ import annotations

import json
import logging
import pickle
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from transformers import AutoModel, AutoTokenizer

try:
    from ..config import Settings, get_settings
except ImportError:
    from config import Settings, get_settings  # type: ignore


SERVICE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SERVICE_DIR.parent
WEB_DIR = BACKEND_DIR.parent
logger = logging.getLogger(__name__)


class BertClassifierError(RuntimeError):
    """Raised when the classifier cannot load or produce predictions."""


class BERTMultiTaskClassifier(nn.Module):
    """Matches the training-time architecture for inference."""

    def __init__(self, model_name: str, num_disciplines: int, num_subfields: int, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.discipline_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_disciplines),
        )
        self.subfield_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_subfields),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.pooler_output)
        discipline_logits = self.discipline_classifier(pooled)
        subfield_logits = self.subfield_classifier(pooled)
        return discipline_logits, subfield_logits


@dataclass
class Thresholds:
    values: np.ndarray
    class_to_threshold: Dict[str, float]


class BertClassifierService:
    """Helper around the fine-tuned SciBERT multi-task model."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = torch.device(settings.model_device)
        self.discipline_model_dir = settings.discipline_model_path
        self.subfield_model_dir = settings.subfield_model_path

        self.tokenizer = None
        self.model = None
        self.discipline_encoder: LabelEncoder | None = None
        self.subfield_encoder: MultiLabelBinarizer | None = None

        self.model_dir = self._resolve_model_directory()
        threshold_path = self._resolve_threshold_path(settings.thresholds_path)
        self.thresholds = self._load_thresholds(threshold_path)

        self._load_model()

    def _load_model(self) -> None:
        model_dir = self.model_dir

        config_path = model_dir / "config.json"
        encoder_path = model_dir / "label_encoders.pkl"
        weight_path = model_dir / "pytorch_model.bin"

        if not config_path.exists() or not encoder_path.exists() or not weight_path.exists():
            raise BertClassifierError("Model artifacts missing expected files")

        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)

        try:
            model_name = config["model_name"]
            num_disciplines = int(config["num_disciplines"])
            num_subfields = int(config["num_subfields"])
        except KeyError as exc:
            raise BertClassifierError(f"Invalid model configuration: {exc}") from exc

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = BERTMultiTaskClassifier(
            model_name=model_name,
            num_disciplines=num_disciplines,
            num_subfields=num_subfields,
        ).to(self.device)

        try:
            state_dict = torch.load(weight_path, map_location=self.device)
        except (TypeError, pickle.UnpicklingError):
            state_dict = torch.load(weight_path, map_location=self.device, weights_only=False)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self._load_encoders(encoder_path)

    def _load_encoders(self, encoder_path: Path) -> None:
        try:
            from numpy.core.multiarray import _reconstruct  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - optional dependency
            _reconstruct = None  # type: ignore

        try:
            from torch.serialization import add_safe_globals  # type: ignore[attr-defined]

            safe_items = [LabelEncoder, MultiLabelBinarizer]
            if _reconstruct is not None:
                safe_items.append(_reconstruct)
            add_safe_globals(safe_items)
        except Exception:
            pass

        try:
            encoders = torch.load(encoder_path, map_location="cpu")
        except (TypeError, pickle.UnpicklingError):
            encoders = torch.load(encoder_path, map_location="cpu", weights_only=False)
        self.discipline_encoder = encoders["discipline_encoder"]
        self.subfield_encoder = encoders["subfield_encoder"]

    def _load_thresholds(self, threshold_path: Path) -> Thresholds:
        if not threshold_path.exists():
            logger.warning(
                "Threshold file not found at %s. Falling back to default 0.5 thresholds. "
                "Run the threshold optimisation script to generate this file when available.",
                threshold_path,
            )
            return Thresholds(values=np.array([]), class_to_threshold={})

        with threshold_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        values = np.asarray(payload.get("optimal_thresholds", []), dtype=float)
        classes = payload.get("subfield_classes", [])
        if values.size == 0 or len(classes) != values.size:
            raise BertClassifierError("Threshold configuration malformed")

        mapping = {cls: float(thr) for cls, thr in zip(classes, values)}
        return Thresholds(values=values, class_to_threshold=mapping)

    def _resolve_model_directory(self) -> Path:
        candidates = self._unique_paths([
            self.subfield_model_dir,
            self.discipline_model_dir,
            BACKEND_DIR / "model" / "bert_model_subfield",
            BACKEND_DIR / "model" / "bert_model_dis",
            WEB_DIR / "model" / "bert_model_subfield",
            WEB_DIR / "model" / "bert_model_dis",
        ])
        return self._first_existing_path(candidates, expect_directory=True, label="BERT model directory")

    def _resolve_threshold_path(self, preferred: Path) -> Path:
        model_parent = self.model_dir.parent
        candidates = self._unique_paths([
            preferred,
            model_parent / "optimal_thresholds.json",
            BACKEND_DIR / "model" / "optimal_thresholds.json",
            WEB_DIR / "model" / "optimal_thresholds.json",
        ])
        return self._first_existing_path(candidates, expect_directory=False, label="threshold file", required=False)

    def _unique_paths(self, paths: Iterable[Path]) -> List[Path]:
        seen: set[str] = set()
        unique: List[Path] = []
        for path in paths:
            if path is None:
                continue
            normalized = path if path.is_absolute() else (BACKEND_DIR / path)
            key = normalized.resolve().as_posix()
            if key in seen:
                continue
            seen.add(key)
            unique.append(normalized)
        return unique

    def _first_existing_path(
        self,
        candidates: Iterable[Path],
        *,
        expect_directory: bool,
        label: str,
        required: bool = True,
    ) -> Path:
        candidates_list = list(candidates)
        checked: List[Path] = []
        for candidate in candidates_list:
            if expect_directory:
                if candidate.is_dir():
                    return candidate
            else:
                if candidate.is_file():
                    return candidate
            checked.append(candidate)
        if required:
            raise BertClassifierError(
                f"Could not locate {label}. Checked: " + ", ".join(str(path) for path in checked)
            )
        # fallback: return first candidate even if it does not exist so caller can handle
        if candidates_list:
            return candidates_list[0]
        raise BertClassifierError(f"No candidate paths provided for {label}")

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    def classify(self, title: str, abstract: str, top_k: int = 5) -> Dict[str, object]:
        if self.model is None or self.tokenizer is None:
            raise BertClassifierError("Model not initialized")
        if self.discipline_encoder is None or self.subfield_encoder is None:
            raise BertClassifierError("Label encoders missing")

        text = self._combine_text(title, abstract)
        timing_start = time.perf_counter()
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        )
        after_tokenizer = time.perf_counter()
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            discipline_logits, subfield_logits = self.model(
                encoded["input_ids"],
                encoded["attention_mask"],
            )
        after_inference = time.perf_counter()

        discipline_probs = torch.softmax(discipline_logits, dim=1).cpu().numpy()[0]
        subfield_probs = torch.sigmoid(subfield_logits).cpu().numpy()[0]

        discipline_payload = self._format_discipline(discipline_probs)
        after_discipline = time.perf_counter()
        subfield_payload = self._format_subfields(subfield_probs, top_k=top_k)
        after_subfield = time.perf_counter()

        tokenization_time = after_tokenizer - timing_start
        inference_time = after_inference - after_tokenizer
        discipline_post_time = after_discipline - after_inference
        subfield_post_time = after_subfield - after_discipline

        timings = {
            "time_tokenization": tokenization_time,
            "time_inference": inference_time,
            "time_discipline": tokenization_time + inference_time + discipline_post_time,
            "time_subfield": subfield_post_time,
        }

        return {
            "discipline": discipline_payload,
            "subfields": subfield_payload,
            "timings": timings,
        }

    def _combine_text(self, title: str, abstract: str) -> str:
        title_clean = (title or "").strip()
        abstract_clean = abstract.strip()
        return f"{title_clean}. {abstract_clean}" if title_clean else abstract_clean

    def _format_discipline(self, probs: np.ndarray) -> Dict[str, object]:
        indices = probs.argsort()[::-1]
        top3 = []
        for idx in indices[:3]:
            label = self.discipline_encoder.inverse_transform([idx])[0]
            top3.append({"name": label, "confidence": float(probs[idx])})
        best_idx = indices[0]
        return {
            "prediction": top3[0]["name"],
            "confidence": float(probs[best_idx]),
            "top_3": top3,
        }

    def _format_subfields(self, probs: np.ndarray, top_k: int) -> List[Dict[str, object]]:
        indices = probs.argsort()[::-1]
        results: List[Dict[str, object]] = []
        classes = getattr(self.subfield_encoder, "classes_", [])
        for idx in indices[:top_k]:
            if idx >= len(classes):
                continue
            name = classes[idx]
            threshold = self.thresholds.class_to_threshold.get(name, 0.5)
            confidence = float(probs[idx])
            results.append(
                {
                    "name": name,
                    "confidence": confidence,
                    "threshold": float(threshold),
                    "above_threshold": confidence >= threshold,
                }
            )
        return results


@lru_cache()
def get_bert_service() -> BertClassifierService:
    return BertClassifierService(get_settings())


__all__ = ["BertClassifierService", "BertClassifierError", "get_bert_service"]
