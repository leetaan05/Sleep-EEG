# Sleep EEG

SleepCare phân loại 5 giai đoạn giấc ngủ từ EEG. Repo gồm chuẩn bị dữ liệu Sleep-EDF, huấn luyện SLARDA với hai backbone CNN và DINOv3, xuất CNN sang ONNX và chạy ứng dụng React/FastAPI.

## Chuẩn bị dữ liệu và huấn luyện

Đặt các cặp bản ghi Sleep-EDF (PSG và Hypnogram) dưới `raw/`. Cài PyTorch phù hợp với CPU/GPU và chạy từ thư mục gốc:

```powershell
python -m pip install -r SLARDA_DINOv3/requirements.txt
python -m pip install scikit-learn
python raw/prepare_sleep_edf.py --raw-root raw --output-root processed_dataset --normalization zscore --seed 42
python raw/repack_subject_split.py
```

- **SLARDA CNN**. Chạy CPC, huấn luyện classifier trên miền nguồn, rồi thích ứng sang miền đích theo [hướng dẫn SlardaEEG](SlardaEEG/README.md).
- **SLARDA + DINOv3**. Làm theo [hướng dẫn dữ liệu và Colab](SLARDA_DINOv3/DATASET_PIPELINE_README.md), gồm cách cung cấp checkpoint DINOv3 và chạy huấn luyện.
- **Xuất mô hình vừa huấn luyện**. Chạy `python -m pip install onnx onnxruntime`, sau đó làm theo [hướng dẫn xuất CNN sang ONNX](docs/WEB.md#kiểm-thử-và-xuất-lại-model). Backend kiểm tra SHA-256 trong catalog. Cập nhật catalog nếu thay trọng số. Bản ONNX DINOv3 có sẵn là checkpoint QuickRun để thử trên máy cá nhân.

## Chạy ứng dụng

```powershell
docker build -t sleep-eeg .
docker run --rm -p 127.0.0.1:8080:8080 sleep-eeg
```

Mở http://127.0.0.1:8080 để dùng ba mô hình CNN có sẵn. Xem [hướng dẫn chạy local và cấu hình Vercel](docs/WEB.md) để chạy ngoài Docker hoặc dùng mô hình DINOv3 thử nghiệm. Ứng dụng dùng cho nghiên cứu.

Mã nguồn được tổng hợp từ [deploy](https://github.com/leetaan05/deploy) và [Slarda_DinoV3](https://github.com/leetaan05/Slarda_DinoV3) theo bản hiện có trong thư mục SleepCare. Xem [giấy phép mã SLARDA](SLARDA_DINOv3/Autorgressive_Adaptation/LICENSE) và [giấy phép DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
