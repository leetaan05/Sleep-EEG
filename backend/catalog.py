"""Public model descriptors and pinned server-side artifact identities."""
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL = "slarda-subject"
MODELS = {
    "slarda-subject": {
        "key": "slarda-subject", "id": "slarda-subject:8257d5b1006e",
        "name": "SLARDA · SC → ST",
        "description": "CNN thích ứng từ Sleep Cassette sang Sleep Telemetry.",
        "note": "Checkpoint subject_split/slarda_a_to_b.pt; phân hoạch theo người tham gia.",
        "engine": "onnxruntime-cpu", "max_batch_epochs": 64,
        "smoke_test_only": False, "normalization_floor": 1e-6,
        "file": "slarda-subject.onnx",
        "sha256": "8257d5b1006e7acb08e56cbb922603ce3d798b5b1ab3ce977254777f1f4d57ca",
    },
    "source-subject": {
        "key": "source-subject", "id": "source-subject:211158d81af8",
        "name": "Source-only · SC",
        "description": "CNN huấn luyện trên Sleep Cassette, trước bước thích ứng SLARDA.",
        "note": "Checkpoint subject_split/source_a.pt; cùng phân hoạch với SLARDA.",
        "engine": "onnxruntime-cpu", "max_batch_epochs": 64,
        "smoke_test_only": False, "normalization_floor": 1e-6,
        "file": "source-subject.onnx",
        "sha256": "211158d81af811af240b776c43f0291b3c36ef4cbab130f2a90bde318316dcc6",
    },
    "slarda-dinov3-quick": {
        "key": "slarda-dinov3-quick",
        "id": "slarda-dinov3-quick:4502866c503a",
        "name": "SLARDA + DINOv3",
        "description": "Phổ EEG → DINOv3 ViT-S/16 → bộ phân loại 5 giai đoạn.",
        "note": "Bundle thử nghiệm trên tập nhỏ 80 epoch; chưa đại diện chất lượng model huấn luyện đầy đủ.",
        "engine": "onnxruntime-cpu", "max_batch_epochs": 4,
        "smoke_test_only": True, "normalization_floor": 1e-6,
        "file": "slarda-dinov3-quick.onnx",
        "sha256": "4502866c503ad9b1a543e58f7b13d3a0fca146eeccdc0a60c88059293d8b921b",
    },
    "cnn-source": {
        "key": "cnn-source", "id": "sleep-cnn-source:b52c50097fe9",
        "name": "EEG_M_SL · CNN source-only",
        "description": "EEG → CNN encoder → bộ phân loại 5 giai đoạn.",
        "note": "Baseline CNN source-only để đối chiếu; model nghiên cứu, không dùng chẩn đoán.",
        "engine": "onnxruntime-cpu", "max_batch_epochs": 64,
        "smoke_test_only": False, "normalization_floor": 1e-8,
        "file": "sleep-cnn-source.onnx",
        "sha256": "b52c50097fe98800130d7c83385fa432548d818f03a27fcedcc49ab9a61144b1",
    },
}


def public_catalog():
    fields = ("key", "id", "name", "description", "note", "engine", "max_batch_epochs", "smoke_test_only")
    return {"default_model": DEFAULT_MODEL, "models": [
        {**{field: spec[field] for field in fields}, "available": (MODEL_DIR / spec["file"]).is_file()}
        for spec in MODELS.values()
    ]}
