#!/usr/bin/env python3
"""Convert Sleep-EDF PSG/hypnogram files to the tensors expected by SLARDA.

The output layout is ``<output-root>/EEG/{train,val,test}_{a,b}.pt``.  Each
file is a dictionary with ``samples`` shaped ``[N, 1, 3000]`` and ``labels``
shaped ``[N]``.  Domain ``a`` is sleep-cassette and domain ``b`` is
sleep-telemetry, matching the original SLARDA dataloader.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

try:
    import pyedflib
except ImportError:  # Python 3.13 on Windows may not have a pyedflib wheel.
    pyedflib = None
try:
    import edfio
except ImportError:
    edfio = None
if pyedflib is None and edfio is None:  # pragma: no cover - missing dependencies
    raise SystemExit(
        "Install `pyedflib` (or the pure-Python fallback `edfio`) "
        "before processing EDF files."
    )
_EDF_BACKEND = "pyedflib" if pyedflib is not None else "edfio"


LABEL_MAP = {"w": 0, "1": 1, "2": 2, "3": 3, "4": 3, "r": 4}
DOMAIN_MAP = {"sleep-cassette": "a", "sleep-telemetry": "b"}
TARGET_FS = 100.0
EPOCH_SECONDS = 30.0
CHANNEL_DEFAULT = "EEG Fpz-Cz"


def _description(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    return str(value).strip()


def _stage(value: object) -> int | None:
    text = _description(value).lower()
    match = re.search(r"sleep\s*stage\s*([w1-4r])\b", text)
    if match is None:
        match = re.fullmatch(r"([w1-4r])", text)
    return LABEL_MAP.get(match.group(1)) if match else None


def _pair_files(raw_root: Path) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    for source_domain, domain_id in DOMAIN_MAP.items():
        folder = raw_root / source_domain
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing dataset domain: {folder}")
        hypnograms = {
            path.name[:6]: path
            for path in folder.glob("*-Hypnogram.edf")
        }
        for psg in sorted(folder.glob("*-PSG.edf")):
            subject = psg.name[:6]
            hypnogram = hypnograms.get(subject)
            if hypnogram is None:
                print(f"[skip] no hypnogram for {psg.name}")
                continue
            pairs.append(
                {
                    "domain": domain_id,
                    "source_domain": source_domain,
                    "subject": subject,
                    # Sleep-EDF's final character in this six-character key
                    # identifies the night; the first five identify a person.
                    "participant_id": subject[:5],
                    "psg": str(psg),
                    "hypnogram": str(hypnogram),
                }
            )
    if not pairs:
        raise RuntimeError(f"No PSG/hypnogram pairs found below {raw_root}")
    return pairs


def _find_channel(labels: Iterable[str], requested: str) -> int:
    clean = [str(label).strip() for label in labels]
    wanted = requested.strip().lower()
    for index, label in enumerate(clean):
        if label.lower() == wanted:
            return index
    # A small fallback makes the script robust to harmless EDF label suffixes.
    for index, label in enumerate(clean):
        if wanted in label.lower() or label.lower() in wanted:
            return index
    raise KeyError(f"Channel {requested!r} not present; available channels: {clean}")


def _read_signal(path: Path, channel: str, target_fs: float) -> np.ndarray:
    if _EDF_BACKEND == "edfio":
        edf = edfio.read_edf(path)
        signal = edf.get_signal(channel)
        values = np.asarray(signal.data, dtype=np.float32)
        sample_rate = float(signal.sampling_frequency)
        if abs(sample_rate - target_fs) > 1e-6:
            from scipy.signal import resample_poly

            values = resample_poly(values, int(round(target_fs)), int(round(sample_rate))).astype(np.float32)
        return np.nan_to_num(values, copy=False)
    try:
        reader = pyedflib.EdfReader(str(path))
    except (OSError, RuntimeError) as exc:
        if edfio is None:
            raise
        print(f"[fallback: edfio] {path.name}: {exc}")
        signal = edfio.read_edf(path).get_signal(channel)
        values = np.asarray(signal.data, dtype=np.float32)
        sample_rate = float(signal.sampling_frequency)
        if abs(sample_rate - target_fs) > 1e-6:
            from scipy.signal import resample_poly

            values = resample_poly(values, int(round(target_fs)), int(round(sample_rate))).astype(np.float32)
        return np.nan_to_num(values, copy=False)
    try:
        index = _find_channel(reader.getSignalLabels(), channel)
        signal = np.asarray(reader.readSignal(index), dtype=np.float32)
        sample_rate = float(reader.getSampleFrequency(index))
    finally:
        reader.close()
    if not np.isfinite(signal).all():
        signal = np.nan_to_num(signal, copy=False)
    if abs(sample_rate - target_fs) > 1e-6:
        # Sleep-EDF signals are normally already 100 Hz.  This fallback keeps
        # the output contract deterministic for files with a different rate.
        from scipy.signal import resample_poly

        numerator = int(round(target_fs))
        denominator = int(round(sample_rate))
        signal = resample_poly(signal, numerator, denominator).astype(np.float32)
    return signal


def _read_annotations(path: Path) -> list[tuple[float, float, int]]:
    if _EDF_BACKEND == "edfio":
        annotations = edfio.read_edf(path).get_annotations()
        result = []
        for annotation in annotations:
            label = _stage(annotation.text)
            if label is not None:
                result.append((float(annotation.onset), float(annotation.duration), label))
        return result
    try:
        reader = pyedflib.EdfReader(str(path))
    except (OSError, RuntimeError) as exc:
        if edfio is None:
            raise
        print(f"[fallback: edfio] {path.name}: {exc}")
        result = []
        for annotation in edfio.read_edf(path).get_annotations():
            label = _stage(annotation.text)
            if label is not None:
                result.append((float(annotation.onset), float(annotation.duration), label))
        return result
    try:
        onsets, durations, descriptions = reader.readAnnotations()
    finally:
        reader.close()
    result = []
    for onset, duration, description in zip(onsets, durations, descriptions):
        label = _stage(description)
        if label is None:
            continue
        result.append((float(onset), float(duration), label))
    return result


def _process_pair(
    pair: dict[str, str],
    channel: str,
    normalization: str,
    min_coverage: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    signal = _read_signal(Path(pair["psg"]), channel, TARGET_FS)
    annotations = _read_annotations(Path(pair["hypnogram"]))
    epoch_size = int(round(TARGET_FS * EPOCH_SECONDS))
    n_epochs = min(
        signal.size // epoch_size,
        int(np.ceil(max((onset + duration for onset, duration, _ in annotations), default=0) / EPOCH_SECONDS)),
    )
    samples: list[np.ndarray] = []
    labels: list[int] = []
    dropped = Counter()
    for epoch_index in range(n_epochs):
        start = epoch_index * EPOCH_SECONDS
        end = start + EPOCH_SECONDS
        overlap = Counter()
        covered = 0.0
        for onset, duration, label in annotations:
            overlap_start = max(start, onset)
            overlap_end = min(end, onset + duration)
            if overlap_end > overlap_start:
                seconds = overlap_end - overlap_start
                overlap[label] += seconds
                covered += seconds
        if covered < EPOCH_SECONDS * min_coverage or not overlap:
            dropped["insufficient_label_coverage"] += 1
            continue
        best = max(overlap.values())
        winners = [label for label, seconds in overlap.items() if abs(seconds - best) < 1e-6]
        if len(winners) != 1:
            dropped["ambiguous_label"] += 1
            continue
        window = signal[epoch_index * epoch_size : (epoch_index + 1) * epoch_size].copy()
        if normalization == "zscore":
            mean = float(window.mean())
            std = float(window.std())
            window = (window - mean) / max(std, 1e-6)
        samples.append(window.astype(np.float32, copy=False))
        labels.append(winners[0])
    sample_array = np.stack(samples)[:, None, :] if samples else np.empty((0, 1, epoch_size), dtype=np.float32)
    label_array = np.asarray(labels, dtype=np.int64)
    stats = {
        **pair,
        "epochs_seen": n_epochs,
        "epochs_kept": int(label_array.size),
        "epochs_dropped": int(n_epochs - label_array.size),
        "drop_reasons": dict(dropped),
    }
    return sample_array, label_array, stats


def _split_subjects(subjects: list[str], seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    shuffled = list(subjects)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n == 1:
        return {shuffled[0]: "train"}
    n_train = max(1, int(round(n * 0.70)))
    n_val = max(1, int(round(n * 0.15))) if n >= 3 else 0
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1)
    result = {}
    for subject in shuffled[:n_train]:
        result[subject] = "train"
    for subject in shuffled[n_train : n_train + n_val]:
        result[subject] = "val"
    for subject in shuffled[n_train + n_val :]:
        result[subject] = "test"
    return result


def _save_split(path: Path, samples: list[np.ndarray], labels: list[np.ndarray], epoch_size: int) -> None:
    if samples:
        x = torch.from_numpy(np.concatenate(samples, axis=0)).float()
        y = torch.from_numpy(np.concatenate(labels, axis=0)).long()
    else:
        x = torch.empty((0, 1, epoch_size), dtype=torch.float32)
        y = torch.empty((0,), dtype=torch.long)
    # Google Drive Desktop can reject PyTorch's streaming zip writer when the
    # destination is a synced file.  Finish the write on a local filesystem,
    # then copy the completed artifact into Drive.
    temporary = Path(tempfile.gettempdir()) / f"{path.stem}_{path.suffix[1:]}_sleepedf.pt"
    if temporary.exists():
        temporary.unlink()
    torch.save({"samples": x, "labels": y}, temporary)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(temporary, path)
    temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "processed_dataset")
    parser.add_argument("--channel", default=CHANNEL_DEFAULT)
    parser.add_argument("--normalization", choices=("zscore", "none"), default="zscore")
    parser.add_argument("--min-coverage", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pairs", type=int, default=None, help="Process only the first pairs for a quick smoke test")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.min_coverage <= 1:
        parser.error("--min-coverage must be between 0 and 1")
    output = args.output_root / "EEG"
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{output} is not empty; pass --overwrite to replace generated files")
    output.mkdir(parents=True, exist_ok=True)
    pairs = _pair_files(args.raw_root)
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]
    split_maps = {
        domain: _split_subjects(
            sorted({p["participant_id"] for p in pairs if p["domain"] == domain}), args.seed
        )
        for domain in DOMAIN_MAP.values()
    }
    buckets: dict[tuple[str, str], tuple[list[np.ndarray], list[np.ndarray]]] = defaultdict(lambda: ([], []))
    manifest = []
    epoch_size = int(TARGET_FS * EPOCH_SECONDS)
    for number, pair in enumerate(pairs, start=1):
        split = split_maps[pair["domain"]].get(pair["participant_id"], "train")
        print(f"[{number}/{len(pairs)}] {pair['psg']}")
        x, y, stats = _process_pair(pair, args.channel, args.normalization, args.min_coverage)
        stats["split"] = split
        manifest.append(stats)
        buckets[(split, pair["domain"])][0].append(x)
        buckets[(split, pair["domain"])][1].append(y)
    for split in ("train", "val", "test"):
        for domain in DOMAIN_MAP.values():
            xs, ys = buckets[(split, domain)]
            _save_split(output / f"{split}_{domain}.pt", xs, ys, epoch_size)
    summary = {
        "raw_root": str(args.raw_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "channel": args.channel,
        "target_sample_rate_hz": TARGET_FS,
        "epoch_seconds": EPOCH_SECONDS,
        "normalization": args.normalization,
        "label_map": {"W": 0, "N1": 1, "N2": 2, "N3/N4": 3, "REM": 4},
        "domain_map": {"a": "sleep-cassette", "b": "sleep-telemetry"},
        "seed": args.seed,
        "min_coverage": args.min_coverage,
        "n_pairs": len(pairs),
        "splits": {
            f"{split}_{domain}": {
                "samples": int(
                    sum(
                        int(array.shape[0])
                        for (s, d), (_, label_arrays) in buckets.items()
                        if s == split and d == domain
                        for array in label_arrays
                    )
                )
            }
            for split in ("train", "val", "test")
            for domain in DOMAIN_MAP.values()
        },
    }
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_root / "README.md").write_text(
        "# Processed Sleep-EDF dataset\n\n"
        "Generated by `raw/prepare_sleep_edf.py`. Files in `EEG/` use the original "
        "SLARDA format: `{'samples': float32[N, 1, 3000], 'labels': int64[N]}`. "
        "Domain `a` is sleep-cassette and domain `b` is sleep-telemetry. "
        "See `summary.json` and `manifest.json` for exact provenance.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
