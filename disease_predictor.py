#!/usr/bin/env python3
"""
Train and use a supervised symptom-to-disease classifier.

The model uses Bernoulli Naive Bayes because the dataset already provides
binary symptom columns. It has no third-party dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DATASET_PATH = Path("symptom_disease_dataset.csv")
MODEL_PATH = Path("disease_model.json")
IGNORED_COLUMNS = {"symptoms_text", "disease"}


@dataclass(frozen=True)
class Dataset:
    features: list[str]
    rows: list[dict[str, int]]
    labels: list[str]


def normalize_symptom(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def load_dataset(path: Path) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            raise ValueError(f"Dataset has no header row: {path}")

        features = [name for name in reader.fieldnames if name not in IGNORED_COLUMNS]
        rows: list[dict[str, int]] = []
        labels: list[str] = []

        for line_number, raw_row in enumerate(reader, start=2):
            if not raw_row.get("disease"):
                raise ValueError(f"Missing disease label on line {line_number}")

            row: dict[str, int] = {}
            for feature in features:
                raw_value = raw_row.get(feature, "0")
                if raw_value not in {"0", "1"}:
                    raise ValueError(
                        f"Expected 0/1 for {feature} on line {line_number}, got {raw_value!r}"
                    )
                row[feature] = int(raw_value)

            rows.append(row)
            labels.append(raw_row["disease"])

    if not rows:
        raise ValueError(f"Dataset has no data rows: {path}")

    return Dataset(features=features, rows=rows, labels=labels)


def stratified_split(
    rows: list[dict[str, int]],
    labels: list[str],
    test_size: float,
    seed: int,
) -> tuple[list[dict[str, int]], list[str], list[dict[str, int]], list[str]]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        grouped_indices[label].append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for indices in grouped_indices.values():
        shuffled = indices[:]
        rng.shuffle(shuffled)
        test_count = max(1, round(len(shuffled) * test_size))
        test_indices.extend(shuffled[:test_count])
        train_indices.extend(shuffled[test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    train_rows = [rows[index] for index in train_indices]
    train_labels = [labels[index] for index in train_indices]
    test_rows = [rows[index] for index in test_indices]
    test_labels = [labels[index] for index in test_indices]
    return train_rows, train_labels, test_rows, test_labels


def train_bernoulli_nb(
    rows: list[dict[str, int]],
    labels: list[str],
    features: list[str],
    alpha: float,
) -> dict:
    if alpha <= 0:
        raise ValueError("alpha must be greater than zero")

    class_counts = Counter(labels)
    total_rows = len(labels)
    classes = sorted(class_counts)

    positive_counts: dict[str, Counter[str]] = {label: Counter() for label in classes}
    for row, label in zip(rows, labels):
        for feature in features:
            positive_counts[label][feature] += row[feature]

    priors = {
        label: (class_counts[label] + alpha) / (total_rows + alpha * len(classes))
        for label in classes
    }
    likelihoods: dict[str, dict[str, float]] = {}

    for label in classes:
        denominator = class_counts[label] + 2 * alpha
        likelihoods[label] = {
            feature: (positive_counts[label][feature] + alpha) / denominator
            for feature in features
        }

    return {
        "model_type": "bernoulli_naive_bayes",
        "features": features,
        "classes": classes,
        "class_counts": dict(class_counts),
        "priors": priors,
        "likelihoods": likelihoods,
        "alpha": alpha,
    }


def row_log_scores(model: dict, row: dict[str, int]) -> dict[str, float]:
    scores: dict[str, float] = {}
    features = model["features"]

    for label in model["classes"]:
        score = math.log(model["priors"][label])
        likelihoods = model["likelihoods"][label]

        for feature in features:
            probability = likelihoods[feature]
            score += math.log(probability if row[feature] else 1 - probability)

        scores[label] = score

    return scores


def probabilities_from_log_scores(scores: dict[str, float]) -> list[tuple[str, float]]:
    max_score = max(scores.values())
    exp_scores = {
        label: math.exp(score - max_score)
        for label, score in scores.items()
    }
    total = sum(exp_scores.values())
    probabilities = [
        (label, exp_score / total)
        for label, exp_score in exp_scores.items()
    ]
    return sorted(probabilities, key=lambda item: item[1], reverse=True)


def predict(model: dict, row: dict[str, int]) -> list[tuple[str, float]]:
    return probabilities_from_log_scores(row_log_scores(model, row))


def evaluate(model: dict, rows: list[dict[str, int]], labels: list[str]) -> dict:
    confusion: dict[str, Counter[str]] = {
        label: Counter()
        for label in model["classes"]
    }
    correct = 0

    for row, expected in zip(rows, labels):
        predicted = predict(model, row)[0][0]
        confusion[expected][predicted] += 1
        correct += int(predicted == expected)

    total = len(labels)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "confusion": {label: dict(values) for label, values in confusion.items()},
    }


def save_model(model: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as model_file:
        json.dump(model, model_file, indent=2, sort_keys=True)
        model_file.write("\n")


def load_model(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Train it first with: python3 disease_predictor.py train"
        )

    with path.open(encoding="utf-8") as model_file:
        model = json.load(model_file)

    required_keys = {"features", "classes", "priors", "likelihoods"}
    missing = required_keys - set(model)
    if missing:
        raise ValueError(f"Model file is missing required keys: {', '.join(sorted(missing))}")

    return model


def symptoms_to_row(symptoms: Iterable[str], features: list[str]) -> tuple[dict[str, int], list[str]]:
    feature_set = set(features)
    normalized = [normalize_symptom(symptom) for symptom in symptoms if symptom.strip()]
    unknown = sorted({symptom for symptom in normalized if symptom not in feature_set})
    selected = {symptom for symptom in normalized if symptom in feature_set}
    row = {feature: int(feature in selected) for feature in features}
    return row, unknown


def parse_symptoms(raw_symptoms: str) -> list[str]:
    normalized = raw_symptoms.replace("|", ",")
    return [part.strip() for part in normalized.split(",") if part.strip()]


def print_prediction_table(predictions: list[tuple[str, float]], top: int) -> None:
    print("Predicted diseases:")
    for rank, (label, probability) in enumerate(predictions[:top], start=1):
        print(f"{rank}. {label}: {probability:.2%}")


def command_train(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.dataset)
    train_rows, train_labels, test_rows, test_labels = stratified_split(
        dataset.rows,
        dataset.labels,
        test_size=args.test_size,
        seed=args.seed,
    )
    evaluation_model = train_bernoulli_nb(
        train_rows,
        train_labels,
        dataset.features,
        alpha=args.alpha,
    )
    metrics = evaluate(evaluation_model, test_rows, test_labels)
    model = train_bernoulli_nb(
        dataset.rows,
        dataset.labels,
        dataset.features,
        alpha=args.alpha,
    )
    model["evaluation"] = {
        "test_size": args.test_size,
        "seed": args.seed,
        "accuracy": metrics["accuracy"],
        "correct": metrics["correct"],
        "total": metrics["total"],
    }
    save_model(model, args.model)

    print(f"Trained {model['model_type']} model")
    print(f"Dataset rows: {len(dataset.rows)}")
    print(f"Input symptom features: {len(dataset.features)}")
    print(f"Disease classes: {len(model['classes'])}")
    print(f"Test accuracy: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
    print(f"Saved model: {args.model}")


def command_predict(args: argparse.Namespace) -> None:
    model = load_model(args.model)

    if args.symptoms:
        raw_symptoms = args.symptoms
    else:
        print("Enter symptoms separated by commas.")
        print(f"Available symptoms: {', '.join(model['features'])}")
        raw_symptoms = input("Symptoms: ")

    row, unknown = symptoms_to_row(parse_symptoms(raw_symptoms), model["features"])
    if unknown:
        print(f"Ignored unknown symptoms: {', '.join(unknown)}")

    if not any(row.values()):
        raise ValueError("No known symptoms were provided.")

    print_prediction_table(predict(model, row), top=args.top)
    print("Note: this is a dataset-based prediction aid, not a medical diagnosis.")


def command_symptoms(args: argparse.Namespace) -> None:
    if args.model.exists():
        features = load_model(args.model)["features"]
    else:
        features = load_dataset(args.dataset).features

    print("Supported symptoms:")
    for feature in features:
        print(f"- {feature}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and use a supervised disease prediction model from symptom data.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and save the classifier.")
    train_parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    train_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--alpha", type=float, default=1.0)
    train_parser.set_defaults(func=command_train)

    predict_parser = subparsers.add_parser("predict", help="Predict disease from user symptoms.")
    predict_parser.add_argument("symptoms", nargs="?", help="Comma- or pipe-separated symptoms.")
    predict_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    predict_parser.add_argument("--top", type=int, default=5)
    predict_parser.set_defaults(func=command_predict)

    symptoms_parser = subparsers.add_parser("symptoms", help="List supported input symptoms.")
    symptoms_parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    symptoms_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    symptoms_parser.set_defaults(func=command_symptoms)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
