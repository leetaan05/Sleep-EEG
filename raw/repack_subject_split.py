#!/usr/bin/env python3
"""Repack existing Sleep-EDF tensors with participant-disjoint splits.

This does not read or preprocess EDF files. It uses the per-record epoch counts
and old split assignments in processed_dataset/manifest.json to recover each
record's contiguous slice from the existing .pt files, then writes new tensors
under processed_dataset_subject_split/.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


SPLITS = ("train", "val", "test")
DOMAINS = ("a", "b")
EPOCH_SHAPE = (1, 3000)


def _split_groups(groups: list[str], seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    shuffled = sorted(groups)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n < 1:
        return {}
    if n == 1:
        return {shuffled[0]: "train"}
    n_train = max(1, int(round(n * 0.70)))
    n_val = max(1, int(round(n * 0.15))) if n >= 3 else 0
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1)
    result: dict[str, str] = {}
    for group in shuffled[:n_train]:
        result[group] = "train"
    for group in shuffled[n_train : n_train + n_val]:
        result[group] = "val"
    for group in shuffled[n_train + n_val :]:
        result[group] = "test"
    return result


def _safe_load(path: Path) -> dict[str, torch.Tensor]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or not {"samples", "labels"} <= payload.keys():
        raise ValueError(f"Unexpected tensor payload in {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("processed_dataset"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("processed_dataset_subject_split")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    manifest_path = input_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        raise ValueError(f"Expected a non-empty record list in {manifest_path}")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"{output_root} is not empty; choose a new --output-root to avoid overwriting data"
        )

    # Sleep-EDF filenames encode participant in the first five characters;
    # the sixth character identifies a recording/night.
    participant_for_row: list[str] = []
    for row in manifest:
        subject = str(row["subject"])
        if len(subject) < 5:
            raise ValueError(f"Unexpected Sleep-EDF subject key: {subject!r}")
        participant = str(row.get("participant_id", subject[:5]))
        if participant != subject[:5]:
            raise ValueError(
                f"Manifest participant_id does not match the Sleep-EDF filename key: {row}"
            )
        participant_for_row.append(participant)

    assignment: dict[tuple[str, str], str] = {}
    participant_counts: dict[str, dict[str, int]] = {}
    for domain in DOMAINS:
        participants = sorted(
            {
                participant_for_row[i]
                for i, row in enumerate(manifest)
                if str(row["domain"]) == domain
            }
        )
        per_domain = _split_groups(participants, args.seed)
        for participant, split in per_domain.items():
            assignment[(domain, participant)] = split
        participant_counts[domain] = dict(Counter(per_domain.values()))

    rewritten_manifest: list[dict[str, object]] = []
    target_totals: dict[tuple[str, str], int] = defaultdict(int)
    source_rows: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(manifest):
        domain = str(row["domain"])
        old_split = str(row["split"])
        if domain not in DOMAINS or old_split not in SPLITS:
            raise ValueError(f"Unexpected domain/split in manifest row {i}: {row}")
        new_split = assignment[(domain, participant_for_row[i])]
        count = int(row["epochs_kept"])
        if count < 0:
            raise ValueError(f"Negative epochs_kept in manifest row {i}")
        target_totals[(new_split, domain)] += count
        source_rows[(old_split, domain)].append(i)
        updated = dict(row)
        updated["participant_id"] = participant_for_row[i]
        updated["original_split"] = old_split
        updated["split"] = new_split
        rewritten_manifest.append(updated)

    output_eeg = output_root / "EEG"
    output_eeg.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="sleepedf_subject_split_"))
    sample_maps: dict[tuple[str, str], np.memmap] = {}
    label_maps: dict[tuple[str, str], np.memmap] = {}
    output_offsets: Counter[tuple[str, str]] = Counter()
    try:
        for key in [(split, domain) for split in SPLITS for domain in DOMAINS]:
            n = target_totals[key]
            sample_maps[key] = np.memmap(
                scratch / f"{key[0]}_{key[1]}_samples.bin",
                mode="w+",
                dtype=np.float32,
                shape=(n, *EPOCH_SHAPE),
            )
            label_maps[key] = np.memmap(
                scratch / f"{key[0]}_{key[1]}_labels.bin",
                mode="w+",
                dtype=np.int64,
                shape=(n,),
            )

        for old_split in SPLITS:
            for domain in DOMAINS:
                key = (old_split, domain)
                rows = source_rows[key]
                source_path = input_root / "EEG" / f"{old_split}_{domain}.pt"
                payload = _safe_load(source_path)
                x = payload["samples"].detach().cpu()
                y = payload["labels"].detach().cpu()
                if tuple(x.shape[1:]) != EPOCH_SHAPE or x.shape[0] != y.shape[0]:
                    raise ValueError(
                        f"Unexpected tensor shapes in {source_path}: {tuple(x.shape)}, {tuple(y.shape)}"
                    )
                expected = sum(int(manifest[i]["epochs_kept"]) for i in rows)
                if x.shape[0] != expected:
                    raise ValueError(
                        f"Manifest/tensor mismatch for {source_path}: tensor has {x.shape[0]} "
                        f"epochs, manifest accounts for {expected}. Refusing to guess record slices."
                    )

                source_offset = 0
                for row_index in rows:
                    count = int(manifest[row_index]["epochs_kept"])
                    participant = participant_for_row[row_index]
                    new_split = assignment[(domain, participant)]
                    out_key = (new_split, domain)
                    end = source_offset + count
                    out_start = output_offsets[out_key]
                    out_end = out_start + count
                    if count:
                        sample_maps[out_key][out_start:out_end] = x[source_offset:end].numpy()
                        label_maps[out_key][out_start:out_end] = y[source_offset:end].numpy()
                    output_offsets[out_key] = out_end
                    source_offset = end
                del payload, x, y
                gc.collect()
                print(f"Repacked {source_path.name}: {source_offset:,} epochs")

        for key in [(split, domain) for split in SPLITS for domain in DOMAINS]:
            if output_offsets[key] != target_totals[key]:
                raise RuntimeError(
                    f"Output count mismatch for {key}: {output_offsets[key]} != {target_totals[key]}"
                )
            sample_maps[key].flush()
            label_maps[key].flush()
            temporary = scratch / f"{key[0]}_{key[1]}.pt"
            payload = {
                "samples": torch.from_numpy(sample_maps[key]),
                "labels": torch.from_numpy(label_maps[key]),
            }
            torch.save(payload, temporary)
            del payload
            gc.collect()
            shutil.copyfile(temporary, output_eeg / temporary.name)
            temporary.unlink()

        # Assert no participant is assigned to more than one split per domain.
        participant_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in rewritten_manifest:
            participant_splits[(str(row["domain"]), str(row["participant_id"]))].add(
                str(row["split"])
            )
        conflicts = {k: v for k, v in participant_splits.items() if len(v) != 1}
        if conflicts:
            raise RuntimeError(f"Participant leakage detected after repacking: {conflicts}")

        summary = {
            "source_dataset": str(input_root),
            "split_unit": "participant_id (first five characters of Sleep-EDF subject key)",
            "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "seed": args.seed,
            "preprocessing_reused": True,
            "split_method": "participant-disjoint, independently within each domain",
            "domain_map": {"a": "sleep-cassette", "b": "sleep-telemetry"},
            "channel": "EEG Fpz-Cz",
            "target_sample_rate_hz": 100.0,
            "epoch_seconds": 30.0,
            "normalization": "zscore (reused from source tensors)",
            "label_map": {"W": 0, "N1": 1, "N2": 2, "N3/N4": 3, "REM": 4},
            "participant_counts": participant_counts,
            "splits": {
                f"{split}_{domain}": {"samples": int(target_totals[(split, domain)])}
                for split in SPLITS
                for domain in DOMAINS
            },
        }
        (output_root / "manifest.json").write_text(
            json.dumps(rewritten_manifest, indent=2), encoding="utf-8"
        )
        (output_root / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        (output_root / "README.md").write_text(
            "# Sleep-EDF participant-disjoint tensors\n\n"
            "Repacked from the existing processed tensors; EDF preprocessing was not rerun. "
            "Participants are assigned to exactly one of train/val/test independently in each domain. "
            "The tensor layout remains `EEG/{train,val,test}_{a,b}.pt` with `samples` and `labels`. "
            "See `summary.json` and `manifest.json` for split provenance.\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2))
    finally:
        for mmap in (*sample_maps.values(), *label_maps.values()):
            mmap.flush()
            mmap._mmap.close()
        sample_maps.clear()
        label_maps.clear()
        gc.collect()
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
