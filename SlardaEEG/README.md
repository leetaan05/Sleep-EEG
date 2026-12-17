# SLARDA EEG: Sleep Cassette → Sleep Telemetry

Đây là bản EEG-only được tách từ mã trong `Slaada/` để tái lập thí nghiệm trên dữ liệu Sleep-EDF đã xử lý sẵn trong workspace. Mã clone ban đầu trong `Slaada/` được giữ nguyên. Thư mục này gồm CPC, huấn luyện bộ phân loại miền nguồn và thích ứng SLARDA sang miền đích.

## Bố cục và dữ liệu

- `models.py`, `data.py`: encoder EEG, CPC, classifier, domain discriminator và loader.
- `train_cpc.py`: CPC tự giám sát trên EEG miền nguồn; không dùng nhãn để tính loss.
- `train_source.py`: nạp encoder CPC, rồi huấn luyện bộ phân loại trên nhãn của miền nguồn.
- `adapt_slarda.py`: adversarial domain alignment và mean-teacher pseudo-labeling.

Ánh xạ miền cố định: `a = sleep-cassette`, `b = sleep-telemetry`. Input là kênh `EEG Fpz-Cz`, 100 Hz, 30 giây (`[N,1,3000]`). Nhãn là `W=0`, `N1=1`, `N2=2`, `N3/N4=3`, `REM=4`. Các tensor hiện có đã được z-score riêng từng epoch.

Pipeline dùng sáu tensor trong `../processed_dataset_subject_split/EEG/`, được đóng gói lại từ tensor cũ và `manifest.json`; không đọc hay tiền xử lý EDF lại. Người tham gia được chia độc lập theo từng miền, với mã người lấy từ 5 ký tự đầu của mã bản ghi. Bộ cũ `../processed_dataset/` được giữ nguyên. Loader yêu cầu thư mục dữ liệu có dạng `<data-dir>/EEG/{train,val,test}_{a,b}.pt`.

Với seed 42, Cassette (`a`) có 55/12/11 người trong train/validation/test; Telemetry (`b`) có 15/3/4 người. Không có người tham gia nào xuất hiện ở nhiều split trong cùng một miền. Số epoch thay đổi theo split mới; chi tiết nằm trong `../processed_dataset_subject_split/summary.json` và `manifest.json`.

## 1. Mở thư mục dự án và kích hoạt môi trường Conda

Mở Anaconda Prompt rồi chạy:

```bat
cd SlardaEEG
conda activate slarda
```

Kiểm tra PyTorch và GPU RTX 3050 được môi trường nhận:

```bat
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 2. Chạy CPC → source → adaptation

Mặc định là thí nghiệm **Sleep Cassette (`a`) → Sleep Telemetry (`b`)**. Chạy từ `SlardaEEG` sau khi kích hoạt môi trường:

```bat
python train_cpc.py --domain a --epochs 30 --batch-size 64 --output checkpoints/subject_split/cpc_a.pt
python train_source.py --domain a --cpc-checkpoint checkpoints/subject_split/cpc_a.pt --epochs 25 --batch-size 64 --output checkpoints/subject_split/source_a.pt
python adapt_slarda.py --source a --target b --source-checkpoint checkpoints/subject_split/source_a.pt --epochs 15 --batch-size 32 --output-dir checkpoints/subject_split
```

Các lệnh mặc định đọc `../processed_dataset_subject_split/EEG/`. Checkpoint mới được lưu dưới `checkpoints/subject_split/` để không ghi đè kết quả của split cũ. Có thể chỉ định vị trí dữ liệu khác bằng `--data-dir`. Giảm `--batch-size` nếu GPU hết bộ nhớ; batch size chỉ đổi cách gom mẫu, còn split và thứ tự pipeline giữ nguyên.

Để chạy chiều ngược `b → a`, lần lượt huấn luyện CPC trên `b`, huấn luyện source classifier trên `b`, rồi gọi adaptation với `--source b --target a`. Hãy lưu các checkpoint riêng, ví dụ `cpc_b.pt` và `source_b.pt`.

## 3. Thiết lập và đầu ra

Encoder dùng CNN 1D EEG ba tầng (32/64/128 channels), kernel/stride đầu 25/3, sau đó adaptive pooling về 22 latent steps để giữ head tương thích với CPC và domain discriminator. CPC dự đoán 10 latent bước tiếp theo, với GRU hidden size 64. Domain discriminator là GRU hidden size 512 theo cấu hình EEG của nhánh adaptation. Huấn luyện classifier dùng Adam, learning rate `3e-4`; adaptation dùng teacher weight `0.1`, confidence `0.9`, EMA `0.996`, 15 epochs và learning rate `1e-3`.

Các đầu ra chính:

- `checkpoints/subject_split/cpc_a.pt`: encoder và CPC đã học trên source EEG train; chọn epoch theo CPC validation loss.
- `checkpoints/subject_split/source_a.pt`: classifier khởi tạo encoder từ CPC, chọn epoch theo source validation loss.
- `checkpoints/subject_split/slarda_a_to_b.pt`: kết quả adaptation trước khi audit discriminator.
- `checkpoints/subject_split/discriminator_freeze_v1/`: lần chạy adaptation sau khi sửa trạng thái gradient của target model và discriminator; xem `audit_note.md` trong thư mục này để biết kết quả và giới hạn.
- Các file `.json` kế bên checkpoint CPC/source ghi loss/metric theo epoch; file kết quả adaptation ghi classification report, confusion matrix trên **target test** và lịch sử loss.

Không dùng nhãn `train_b` trong adaptation: loader chỉ đưa tín hiệu target vào mô hình. Target validation không được dùng để chọn epoch; nhãn target test chỉ được mở sau khi adaptation kết thúc để báo cáo source-only baseline và SLARDA. Source checkpoint `a/b/c` có sẵn trong `Slaada/` không được tự động nạp vì chưa có provenance khẳng định chúng tương ứng với Sleep Cassette của bộ dữ liệu này.

## Khả năng tái lập và giới hạn

- Đây là phép thử domain adaptation **SC → ST trên phân hoạch Sleep-EDF theo người tham gia**, không phải tái tạo nguyên benchmark Sleep-EDF/SHHS-1/SHHS-2 trong bài báo. Không so trực tiếp metric với bảng kết quả paper.
- Bản này sửa giao diện nhánh CPC thiếu `args.py`/`CNN_AR` bằng entrypoint EEG riêng và đồng bộ nó với encoder SLARDA. Checkpoint cũ của nhánh CPC hoặc source-only không được xem là đầu vào hợp lệ.
- Dữ liệu train Sleep Cassette chiếm vài GiB trong RAM khi nạp; RTX 3050 giữ mini-batch trên GPU, còn tensor toàn tập nằm trên CPU. Máy có ít RAM có thể cần giảm batch size hoặc tạo bản dữ liệu train nhỏ hơn, nhưng khi đó cần ghi lại cấu hình và không còn cùng quy mô thí nghiệm.
- Lưu manifest, `summary.json`, các checkpoint và file kết quả để ghi nhận provenance. Giữ nguyên seed khi so sánh các lần chạy; để tính trung bình nhiều lần, lặp lại từng giai đoạn với seed khác nhau và tách checkpoint theo seed.
