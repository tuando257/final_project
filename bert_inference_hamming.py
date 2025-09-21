#!/usr/bin/env python3
"""
Run discipline and subfield BERT checkpoints on a JSON dataset and report Hamming losses.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer


LOGGER = logging.getLogger(__name__)


class InferenceDataset(Dataset):
    """Tokenizes text for BERT inference."""

    def __init__(self, texts: Sequence[str], tokenizer, max_length: int = 512):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0)
        }


class BERTMultiTaskClassifier(nn.Module):
    """BERT backbone with discipline and subfield heads."""

    def __init__(self, model_name: str, num_disciplines: int, num_subfields: int, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.discipline_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_disciplines)
        )
        self.subfield_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_subfields)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.pooler_output)
        discipline_logits = self.discipline_classifier(pooled)
        subfield_logits = self.subfield_classifier(pooled)
        return discipline_logits, subfield_logits


def load_label_encoders(model_dir: Path) -> Tuple[LabelEncoder, MultiLabelBinarizer]:
    encoder_path = model_dir / "label_encoders.pkl"
    LOGGER.info("Loading label encoders from %s", encoder_path)
    try:
        encoders = torch.load(encoder_path, map_location="cpu", weights_only=False)
    except TypeError:
        encoders = torch.load(encoder_path, map_location="cpu")
    return encoders["discipline_encoder"], encoders["subfield_encoder"]


def load_model(model_dir: Path, device: torch.device) -> Tuple[nn.Module, AutoTokenizer, LabelEncoder, MultiLabelBinarizer, dict]:
    with open(model_dir / "config.json", "r", encoding="utf-8") as handle:
        config = json.load(handle)
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = BERTMultiTaskClassifier(
        config["model_name"],
        config["num_disciplines"],
        config["num_subfields"]
    ).to(device)
    weights_path = model_dir / "pytorch_model.bin"
    LOGGER.info("Loading model weights from %s", weights_path)
    try:
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    discipline_encoder, subfield_encoder = load_label_encoders(model_dir)
    return model, tokenizer, discipline_encoder, subfield_encoder, config


def extract_examples(json_path: Path) -> Tuple[List[str], List[str], List[List[str]]]:
    LOGGER.info("Loading dataset from %s", json_path)
    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    texts, disciplines, subfields = [], [], []
    for subfield_data in data.values():
        for paper in subfield_data.get("papers", []):
            title = paper.get("title", "")
            summary = paper.get("summary", "")
            text = f"{title}. {summary}".strip()
            if not text:
                continue
            disc = paper.get("discipline_readable", "").strip()
            raw_subfields = paper.get("subfields_snake_case") or paper.get("subfields_readable") or []
            if isinstance(raw_subfields, str):
                raw_subfields = [raw_subfields]
            texts.append(text)
            disciplines.append(disc)
            subfields.append([s for s in raw_subfields if s])
    LOGGER.info("Prepared %d papers with text", len(texts))
    return texts, disciplines, subfields


def align_with_encoders(
    texts: Sequence[str],
    discipline_labels: Sequence[str],
    subfield_labels: Sequence[Sequence[str]],
    discipline_encoder: LabelEncoder,
    subfield_encoder: MultiLabelBinarizer
) -> Tuple[List[str], List[str], List[List[str]]]:
    supported_disciplines = set(discipline_encoder.classes_)
    supported_subfields = set(subfield_encoder.classes_)
    filtered_texts, filtered_disciplines, filtered_subfields = [], [], []
    unseen_disciplines, unseen_subfields = set(), set()

    for text, disc, subs in zip(texts, discipline_labels, subfield_labels):
        if disc not in supported_disciplines:
            unseen_disciplines.add(disc)
            continue
        known = [s for s in subs if s in supported_subfields]
        unknown = set(subs) - supported_subfields
        unseen_subfields.update(unknown)
        filtered_texts.append(text)
        filtered_disciplines.append(disc)
        filtered_subfields.append(known)

    if unseen_disciplines:
        LOGGER.warning("Dropped disciplines not seen during training: %s", ", ".join(sorted(unseen_disciplines)))
    if unseen_subfields:
        LOGGER.warning("Ignored unseen subfields: %s", ", ".join(sorted(unseen_subfields)))

    return filtered_texts, filtered_disciplines, filtered_subfields


def run_model(
    model: nn.Module,
    tokenizer,
    texts: Sequence[str],
    batch_size: int,
    device: torch.device,
    max_length: int
) -> Tuple[np.ndarray, np.ndarray]:
    dataset = InferenceDataset(texts, tokenizer, max_length=max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    discipline_probs, subfield_probs = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            discipline_logits, subfield_logits = model(input_ids, attention_mask)
            discipline_probs.append(torch.softmax(discipline_logits, dim=1).cpu().numpy())
            subfield_probs.append(torch.sigmoid(subfield_logits).cpu().numpy())

    return np.vstack(discipline_probs), np.vstack(subfield_probs)


def calculate_top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int) -> float:
    if probs.shape[1] == 0:
        return 0.0
    k = min(k, probs.shape[1])
    top_k_indices = np.argsort(probs, axis=1)[:, -k:]
    hits = []
    for idx in range(len(y_true)):
        true_indices = np.where(y_true[idx] == 1)[0]
        if true_indices.size == 0:
            hits.append(0)
            continue
        hits.append(int(np.intersect1d(top_k_indices[idx], true_indices).size > 0))
    return float(np.mean(hits)) if hits else 0.0


def load_thresholds(
    threshold_path: Path | None,
    subfield_encoder: MultiLabelBinarizer,
    default: float
) -> np.ndarray:
    if threshold_path is None:
        LOGGER.info("Using uniform threshold %.2f for all subfields", default)
        return np.full(len(subfield_encoder.classes_), default, dtype=np.float32)

    LOGGER.info("Loading thresholds from %s", threshold_path)
    with open(threshold_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, dict) and "optimal_thresholds" in data:
        data = data["optimal_thresholds"]

    if isinstance(data, dict):
        thresholds = [float(data.get(cls, default)) for cls in subfield_encoder.classes_]
    else:
        thresholds = list(map(float, data))
        if len(thresholds) != len(subfield_encoder.classes_):
            raise ValueError(
                "Threshold list length does not match number of subfields."
            )
    return np.asarray(thresholds, dtype=np.float32)


def compute_hamming_losses(
    discipline_true: np.ndarray,
    discipline_pred: np.ndarray,
    subfield_true: np.ndarray,
    subfield_pred: np.ndarray,
    num_disciplines: int
) -> Tuple[float, float, float]:
    discipline_hamming = hamming_loss(discipline_true, discipline_pred)
    subfield_hamming = hamming_loss(subfield_true, subfield_pred)

    disc_true_onehot = np.zeros((discipline_true.shape[0], num_disciplines), dtype=int)
    disc_pred_onehot = np.zeros_like(disc_true_onehot)
    disc_true_onehot[np.arange(discipline_true.shape[0]), discipline_true] = 1
    disc_pred_onehot[np.arange(discipline_pred.shape[0]), discipline_pred] = 1

    combined_true = np.hstack([disc_true_onehot, subfield_true])
    combined_pred = np.hstack([disc_pred_onehot, subfield_pred])
    combined_hamming = hamming_loss(combined_true, combined_pred)
    return discipline_hamming, subfield_hamming, combined_hamming


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BERT discipline and subfield inference with Hamming loss reporting"
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Path to JSON dataset")
    parser.add_argument("--discipline-model", type=Path, default=Path("bert_model_dis"), help="Directory with discipline model")
    parser.add_argument("--subfield-model", type=Path, default=Path("bert_model_subfield"), help="Directory with subfield model")
    parser.add_argument("--thresholds", type=Path, help="Optional JSON with per-class thresholds")
    parser.add_argument("--threshold", type=float, default=0.5, help="Fallback threshold when per-class thresholds not provided")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Inference device")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available on this system")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    LOGGER.info("Using device: %s", device)

    texts, discipline_names, subfield_lists = extract_examples(args.dataset)

    discipline_model, discipline_tokenizer, discipline_encoder, _, discipline_config = load_model(args.discipline_model, device)
    subfield_model, subfield_tokenizer, _, subfield_encoder, subfield_config = load_model(args.subfield_model, device)

    texts, discipline_names, subfield_lists = align_with_encoders(
        texts,
        discipline_names,
        subfield_lists,
        discipline_encoder,
        subfield_encoder
    )

    if not texts:
        raise RuntimeError("No samples remain after aligning with label encoders")

    discipline_all = discipline_encoder.transform(discipline_names)
    subfield_all = subfield_encoder.transform(subfield_lists)

    test_size = 0.2
    val_size = 0.1
    random_state = 42

    X_temp, X_test, y_disc_temp, y_disc_test, y_sub_temp, y_sub_test = train_test_split(
        texts,
        discipline_all,
        subfield_all,
        test_size=test_size,
        random_state=random_state,
        stratify=discipline_all,
    )

    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_disc_train, y_disc_val, y_sub_train, y_sub_val = train_test_split(
        X_temp,
        y_disc_temp,
        y_sub_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=y_disc_temp,
    )

    LOGGER.info(
        "Dataset split sizes -> train: %d, val: %d, test: %d",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    discipline_probs, _ = run_model(
        discipline_model,
        discipline_tokenizer,
        X_test,
        args.batch_size,
        device,
        args.max_length
    )

    _, subfield_probs = run_model(
        subfield_model,
        subfield_tokenizer,
        X_test,
        args.batch_size,
        device,
        args.max_length
    )

    discipline_pred = discipline_probs.argmax(axis=1)
    thresholds = load_thresholds(args.thresholds, subfield_encoder, args.threshold)
    subfield_pred = (subfield_probs >= thresholds.reshape(1, -1)).astype(int)

    discipline_hamming, subfield_hamming, combined_hamming = compute_hamming_losses(
        y_disc_test,
        discipline_pred,
        y_sub_test,
        subfield_pred,
        len(discipline_encoder.classes_)
    )

    discipline_accuracy = accuracy_score(y_disc_test, discipline_pred)
    subfield_f1_micro = f1_score(y_sub_test, subfield_pred, average="micro", zero_division=0)
    subfield_top3 = calculate_top_k_accuracy(y_sub_test, subfield_probs, 3)
    subfield_top5 = calculate_top_k_accuracy(y_sub_test, subfield_probs, 5)

    LOGGER.info("Discipline accuracy: %.4f", discipline_accuracy)
    LOGGER.info("Discipline Hamming loss: %.4f", discipline_hamming)
    LOGGER.info("Subfield F1 (micro): %.4f", subfield_f1_micro)
    LOGGER.info("Subfield Top-3 accuracy: %.4f", subfield_top3)
    LOGGER.info("Subfield Top-5 accuracy: %.4f", subfield_top5)
    LOGGER.info("Subfield Hamming loss: %.4f", subfield_hamming)
    LOGGER.info("Combined Hamming loss: %.4f", combined_hamming)


if __name__ == "__main__":
    main()
