"""Export trusted local SLARDA checkpoints; PyTorch is only needed offline.

Usage: python tools/export_subject_split.py --checkpoints /path/to/subject_split
Requires torch>=2.6, onnx==1.17.0, onnxruntime==1.22.1, numpy.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from subject_split_arch import EEGClassifier

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExactTemporalPool(nn.Module):
    """PyTorch AdaptiveAvgPool1d(22) for the fixed 57-step CNN output.

    ONNX's AveragePool cannot represent these overlapping, unequal bins.
    Use the exact floor/ceil boundaries instead of changing model behavior.
    """
    def forward(self, values):
        return torch.cat([
            values[:, :, math.floor(i * 57 / 22):math.ceil((i + 1) * 57 / 22)].mean(-1, keepdim=True)
            for i in range(22)
        ], dim=-1)


class LogitsOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, eeg):
        return self.model(eeg)[0]


def normalize(samples):
    samples = samples.astype(np.float64).reshape(-1, 3000)
    return ((samples - samples.mean(1, keepdims=True)) /
            np.maximum(samples.std(1, keepdims=True), 1e-6)).astype(np.float32)[:, None, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    demo = np.load(ROOT / 'frontend/public/samples/eeg-demo.npy', allow_pickle=False)
    rng = np.random.default_rng(42)
    extra = np.concatenate([
        rng.normal(size=(64, 3000)).astype(np.float32),
        np.zeros((1, 3000), np.float32),
        np.full((1, 3000), 3e-6, np.float32),
        rng.normal(0, 2e-7, size=(1, 3000)).astype(np.float32),
    ])
    inputs = normalize(np.concatenate([demo.reshape(-1, 3000), extra]))
    results_path = args.checkpoints / 'slarda_a_to_b_results.json'
    evaluation = json.loads(results_path.read_text(encoding='utf-8'))
    for key, filename, stage, metric_key, title in [
        ('slarda-subject', 'slarda_a_to_b.pt', 'slarda_adaptation', 'target_test_slarda', 'SLARDA · SC → ST'),
        ('source-subject', 'source_a.pt', 'source_supervised', 'target_test_source_only', 'Source-only · SC'),
    ]:
        path = args.checkpoints / filename
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['stage'] != stage:
            raise ValueError(f'Unexpected checkpoint stage: {path.name}')
        if checkpoint.get('source', checkpoint.get('domain')) != 'a':
            raise ValueError('Expected Sleep Cassette source domain a')
        if stage == 'slarda_adaptation' and checkpoint.get('target') != 'b':
            raise ValueError('Expected Sleep Telemetry target domain b')
        original = EEGClassifier().eval()
        original.load_state_dict(checkpoint['model_state_dict'], strict=True)
        with torch.inference_mode():
            assert original.encoder.feature_extractor(torch.zeros(1, 1, 3000)).shape[-1] == 57
            reference = original(torch.from_numpy(inputs))[0].numpy()
        export_model = copy.deepcopy(original)
        export_model.encoder.temporal_pool = ExactTemporalPool()
        export_model = LogitsOnly(export_model).eval()
        output = ROOT / 'backend/models' / f'{key}.onnx'
        torch.onnx.export(export_model, torch.zeros(2, 1, 3000), str(output),
                          input_names=['eeg'], output_names=['logits'],
                          dynamic_axes={'eeg': {0: 'batch'}, 'logits': {0: 'batch'}},
                          opset_version=17, dynamo=False)
        onnx.checker.check_model(onnx.load(str(output)))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(output), options, providers=['CPUExecutionProvider'])
        errors = []
        for batch_size in [1, 4, 24, 64]:
            actual = np.concatenate([
                session.run(['logits'], {'eeg': inputs[start:start + batch_size]})[0]
                for start in range(0, len(inputs), batch_size)
            ])
            np.testing.assert_allclose(actual, reference, atol=3e-5, rtol=2e-5)
            np.testing.assert_array_equal(actual.argmax(1), reference.argmax(1))
            errors.append(float(np.abs(actual - reference).max()))
        logits = reference[:len(demo)].astype(np.float64)
        exp = np.exp(logits - logits.max(1, keepdims=True))
        fixture = {'checkpoint_sha256': sha256(path), 'logits': logits.tolist(),
                   'predictions': logits.argmax(1).tolist(),
                   'confidences': (exp / exp.sum(1, keepdims=True)).max(1).tolist()}
        (ROOT / 'tests/fixtures' / f'{key}-parity.json').write_text(
            json.dumps(fixture, indent=2) + '\n', encoding='utf-8')
        metrics = evaluation[metric_key]
        metadata = {
            'name': title, 'checkpoint': f'SlardaEEG/checkpoints/subject_split/{filename}',
            'checkpoint_sha256': sha256(path), 'onnx_sha256': sha256(output),
            'results_sha256': sha256(results_path), 'stage': stage, 'seed': checkpoint['seed'],
            'source': 'Sleep Cassette', 'target': 'Sleep Telemetry',
            'input_shape': ['N', 1, 3000], 'class_names': ['W', 'N1', 'N2', 'N3', 'REM'],
            'channel': 'EEG Fpz-Cz', 'sampling_rate_hz': 100, 'epoch_seconds': 30,
            'normalization': 'per-epoch z-score; population std; floor 1e-6',
            'parity': {'epochs': len(inputs), 'batch_sizes': [1, 4, 24, 64],
                       'max_abs_logit_error': max(errors), 'all_predictions_match': True},
            'recorded_target_test': {'accuracy': metrics['accuracy'],
                'macro_f1': metrics['classification_report']['macro avg']['f1-score'],
                'epochs': int(metrics['classification_report']['macro avg']['support'])},
            'evaluation_note': 'Metrics copied from the supplied subject_split results, not recomputed. '
                'This SLARDA run predates the discriminator-freeze audit; no retraining or substitution.',
        }
        (ROOT / 'backend/models' / f'{key}-metadata.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'key': key, 'bytes': output.stat().st_size, **metadata}))


if __name__ == '__main__':
    main()
