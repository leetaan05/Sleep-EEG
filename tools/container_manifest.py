"""Verify the three production artifacts and record build provenance (no EEG)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

from backend.catalog import DEFAULT_MODEL, MODELS, MODEL_DIR

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_MODELS = ("slarda-subject", "source-subject", "cnn-source")


def build_manifest(git_sha: str):
    models = []
    for key in PRODUCTION_MODELS:
        spec = MODELS[key]
        model_path = MODEL_DIR / spec["file"]
        with model_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"Model checksum mismatch: {key}")
        metadata_path = MODEL_DIR / ("metadata.json" if key == "cnn-source" else f"{key}-metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        models.append({
            "key": key, "id": spec["id"], "sha256": digest,
            "checkpoint_sha256": metadata.get("checkpoint_sha256"),
        })
    return {
        "schema_version": 1, "git_sha": git_sha, "app_version": "1.0.0",
        "default_model": DEFAULT_MODEL, "models": models,
        "sample_sha256": hashlib.sha256((ROOT / "dist/samples/eeg-demo.npy").read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("fastapi", "uvicorn", "numpy", "onnxruntime")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument("--output", type=Path, default=ROOT / "release-manifest.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(build_manifest(args.git_sha), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
