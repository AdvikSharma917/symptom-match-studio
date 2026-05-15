#!/usr/bin/env python3
"""
Small dependency-free web app for the disease prediction model.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from disease_predictor import (
    DATASET_PATH,
    MODEL_PATH,
    load_dataset,
    load_model,
    parse_symptoms,
    predict,
    save_model,
    symptoms_to_row,
    train_bernoulli_nb,
)


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"


def display_name(symptom: str) -> str:
    small_words = {"of", "and", "or"}
    words = symptom.replace("_", " ").split()
    return " ".join(
        word if word in small_words else word.capitalize()
        for word in words
    )


def ensure_model(model_path: Path = MODEL_PATH, dataset_path: Path = DATASET_PATH) -> dict:
    if model_path.exists():
        return load_model(model_path)

    dataset = load_dataset(dataset_path)
    model = train_bernoulli_nb(
        dataset.rows,
        dataset.labels,
        dataset.features,
        alpha=1.0,
    )
    save_model(model, model_path)
    return model


class DiseaseAppHandler(BaseHTTPRequestHandler):
    model: dict

    def do_GET(self) -> None:
        parsed_path = urlparse(self.path).path

        if parsed_path == "/":
            self.serve_file(STATIC_DIR / "index.html")
            return

        if parsed_path in {"/favicon.ico", "/favicon.svg"}:
            self.serve_file(STATIC_DIR / "favicon.svg")
            return

        if parsed_path in {"/styles.css", "/app.js"}:
            self.serve_file(STATIC_DIR / parsed_path.removeprefix("/"))
            return

        if parsed_path == "/api/symptoms":
            self.write_json(
                {
                    "symptoms": [
                        {"id": symptom, "label": display_name(symptom)}
                        for symptom in self.model["features"]
                    ],
                    "classes": self.model["classes"],
                }
            )
            return

        if parsed_path.startswith("/static/"):
            requested_path = STATIC_DIR / parsed_path.removeprefix("/static/")
            self.serve_file(requested_path)
            return

        self.write_error(HTTPStatus.NOT_FOUND, "Route not found")

    def do_POST(self) -> None:
        parsed_path = urlparse(self.path).path

        if parsed_path != "/api/predict":
            self.write_error(HTTPStatus.NOT_FOUND, "Route not found")
            return

        try:
            payload = self.read_json_body()
            symptoms = payload.get("symptoms", [])
            free_text = payload.get("freeText", "")

            if not isinstance(symptoms, list) or not all(isinstance(item, str) for item in symptoms):
                raise ValueError("symptoms must be a list of strings")

            if not isinstance(free_text, str):
                raise ValueError("freeText must be a string")

            combined_symptoms = symptoms + parse_symptoms(free_text)
            row, unknown = symptoms_to_row(combined_symptoms, self.model["features"])

            if not any(row.values()):
                self.write_error(
                    HTTPStatus.BAD_REQUEST,
                    "Select or type at least one supported symptom.",
                )
                return

            predictions = [
                {"disease": disease, "probability": probability}
                for disease, probability in predict(self.model, row)[:5]
            ]

            self.write_json(
                {
                    "selectedSymptoms": [
                        {"id": symptom, "label": display_name(symptom)}
                        for symptom, selected in row.items()
                        if selected
                    ],
                    "unknownSymptoms": unknown,
                    "predictions": predictions,
                }
            )
        except json.JSONDecodeError:
            self.write_error(HTTPStatus.BAD_REQUEST, "Request body must be valid JSON.")
        except ValueError as error:
            self.write_error(HTTPStatus.BAD_REQUEST, str(error))

    def read_json_body(self) -> dict:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            return {}

        raw_body = self.rfile.read(content_length).decode("utf-8")
        parsed = json.loads(raw_body)
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object.")
        return parsed

    def serve_file(self, path: Path) -> None:
        resolved = path.resolve()
        static_root = STATIC_DIR.resolve()
        if not resolved.is_file() or static_root not in resolved.parents:
            self.write_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        content_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        body = resolved.read_bytes()

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def write_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def write_error(self, status: HTTPStatus, message: str) -> None:
        self.write_json({"error": message}, status=status)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def run_server(host: str, port: int) -> None:
    DiseaseAppHandler.model = ensure_model()
    server = ThreadingHTTPServer((host, port), DiseaseAppHandler)
    print(f"Disease prediction app running at http://{host}:{port}")
    print("Press Ctrl+C to stop the server.")
    server.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the disease prediction web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_server(args.host, args.port)


if __name__ == "__main__":
    main()
