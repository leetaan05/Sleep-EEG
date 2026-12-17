# SleepCare

Website phân tích giai đoạn giấc ngủ từ EEG: React/Vite + FastAPI + ONNX Runtime CPU.
Frontend gửi dữ liệu theo batch đến Python API; backend chạy trọng số thật.
Repository này dùng Root Directory `./`; cấu hình CI/CD container được hướng dẫn
trong [hướng dẫn triển khai](WEB.md).

## Mô hình

| Lựa chọn | Nguồn | ONNX | Batch tối đa |
| --- | --- | --- | --- |
| **SLARDA · SC → ST** (mặc định) | `SlardaEEG/checkpoints/subject_split/slarda_a_to_b.pt` | 407 KiB | 64 |
| Source-only · SC | `SlardaEEG/checkpoints/subject_split/source_a.pt` | 407 KiB | 64 |
| SLARDA + DINOv3 (chỉ local) | Bundle thử nghiệm hiện có | 83,23 MiB | 4 |
| EEG_M_SL · CNN source-only | Baseline ONNX hiện có | 385 KiB | 64 |

Vercel chỉ đóng gói ba CNN (tổng khoảng 1,17 MiB). DINOv3 vẫn có trong repo
để chạy local nhưng bị loại khỏi gói Vercel. Lựa chọn **SLARDA + DINOv3** vẫn
hiện trong bộ chọn và bị vô hiệu hóa khi thiếu trọng số. Điều này giảm khoảng
83,23 MiB so với bản deploy trước, vốn
bị Vercel từ chối với log 248,98 MB / giới hạn 225 MB.

Hai lựa chọn đầu được xuất từ đúng checkpoint **subject_split**. Encoder CPC đã
được học và tích hợp vào classifier; `cpc_a.pt` riêng lẻ không có bộ phân loại
5 giai đoạn nên không phải một lựa chọn suy luận độc lập. Backend kiểm tra
SHA-256 trước khi nạp; model thiếu/hỏng trả 503, không thay bằng model khác.

SC = Sleep Cassette, ST = Sleep Telemetry. Theo file kết quả đã cung cấp, trên
7.915 epoch target test: SLARDA accuracy **59,25%**, macro-F1 **0,5398**;
source-only accuracy **63,42%**, macro-F1 **0,5533**. Đây là metric ghi lại từ
thí nghiệm gốc, không phải một lần đánh giá lại trong công việc deploy này.
Checkpoint SLARDA được yêu cầu có trước đợt audit discriminator-freeze được
nhắc trong README SlardaEEG; không được tự thay bằng lần chạy khác hay train lại.
DINOv3 QuickRun chỉ huấn luyện thử trên tập nhỏ; không so metric trực tiếp với
subject_split. Kết quả nghiên cứu không dùng chẩn đoán.

## Deploy trên Vercel

Nhánh container chọn preset **Container**, dùng root `Dockerfile` để build
React/Vite + FastAPI + ba CNN ONNX trong một image CPU. Vercel tự build rồi lưu
image trong VCR và chạy dưới dạng Function; Docker Hub là nhánh phát hành riêng.
Không giả định Vercel pull trực tiếp từ Docker Hub hoặc hai bản build có cùng digest.

`vercel.json` tắt Git auto-deploy để việc push/merge không tự chuyển production.
Workflow **Deploy Vercel container preview** tự chạy khi push nhánh
`feat/container-cicd-vercel`, chạy CI rồi deploy vào project staging riêng.
**Không cần merge vào `main` để chạy Preview.** Workflow xác minh Project ID trỏ
tới `sleepcare-container-staging` trước khi deploy. Đặt `PORT=8080` trong project staging. Chưa có cấu hình
tài khoản hoặc phê duyệt thì workflow không deploy. Cấu hình Vite + Python Function
cũ được lưu tại `docs/vercel.legacy.json` để rollback.

Hướng dẫn: [Cấu hình CI/CD](CONTAINER_CICD.md) ·
[Bản triển khai cũ](DEPLOYMENT.md).

## Docker và Docker Hub

```powershell
docker buildx build --platform linux/amd64 --load --build-arg GIT_SHA=local -t sleepcare-slarda:local .
docker run --rm --name sleepcare-local -e PORT=8080 -p 127.0.0.1:8080:8080 sleepcare-slarda:local
```

Mở `http://127.0.0.1:8080`, kiểm tra `/api/health`, `/api/models`, `/api/version`.
Trong terminal khác, chạy `python -m tools.smoke_container --require-revision local`.

Public image dự kiến: `tanlelele1/sleepcare-slarda` (username đã được xác nhận).
Truy vấn public repository hiện trả HTTP 404; chưa có image public đã kiểm chứng.
Vẫn cần Docker Hub token trong GitHub Secrets và xác nhận quyền phân phối trọng số.
Sau khi chủ repo cấu hình các mục trong hướng dẫn và phát hành release `v1.0.0`:

```powershell
# Chỉ chạy sau release thành công.
docker pull tanlelele1/sleepcare-slarda:v1.0.0
docker run --rm -e PORT=8080 -p 127.0.0.1:8080:8080 tanlelele1/sleepcare-slarda:v1.0.0
```

Workflow release chạy lại toàn bộ CI, push đúng image đã smoke test với tag
`vMAJOR.MINOR.PATCH` và `sha-<full-commit>`, rồi kiểm tra pull ẩn danh trên runner mới.
Không tự cập nhật `latest`. Chỉ hỗ trợ `linux/amd64`, ONNX Runtime CPU.

## Chạy local

Cần Node >=22.12 và Python 3.12/3.13.

```powershell
npm.cmd ci
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Trong terminal thứ hai, chạy `npm.cmd run dev`, mở `http://127.0.0.1:5173`.

## Dữ liệu

- Kênh EEG Fpz-Cz, 100 Hz, mỗi cửa sổ 30 giây = 3.000 mẫu.
- `.npy` float32/float64 little-endian, C-contiguous: `[3000]`, `[N,3000]`
  hoặc `[N,1,3000]`; tối đa 2.000 cửa sổ và 64 MiB/file.
- SLARDA/source subject_split dùng z-score từng epoch, population std, floor
  `1e-6`, khớp pipeline dữ liệu huấn luyện. Baseline CNN cũ dùng floor `1e-8`.
- Không nhận EDF trực tiếp hoặc checkpoint do khách tải lên. File mẫu là EEG
  tổng hợp. Backend xử lý tín hiệu trong RAM, không ghi file hay lưu database.
- Báo cáo lưu trên trình duyệt, tối đa 20 bản; có JSON, CSV và in/PDF.
  Mỗi mô hình được lưu thành báo cáo riêng để đối chiếu.

## API

| Endpoint | Mục đích |
| --- | --- |
| `GET /api/models` | Catalog, phiên bản, batch size và model mặc định |
| `GET /api/health?model=slarda-subject` | Kiểm tra runtime và checksum trọng số |
| `POST /api/analyze?model=slarda-subject` | Body `.npy`, `application/octet-stream` |

Không truyền model: dùng `slarda-subject`. Các key khác: `source-subject`,
`slarda-dinov3-quick`, `cnn-source`. Mỗi request tối đa 1 MiB. Frontend chia
batch theo model và giữ đúng model ID qua toàn bộ quá trình phân tích.

## Kiểm thử và xuất lại model

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
npm.cmd run test:frontend
npm.cmd run build
```

`tools/export_subject_split.py` và `tools/subject_split_arch.py` dành cho export
offline, không nằm trong Function. Trong môi trường export có PyTorch >=2.6,
ONNX 1.17 và ONNX Runtime 1.22.1:

```powershell
python tools/export_subject_split.py --checkpoints "PATH/TO/subject_split"
```

Sau khi xuất trọng số mới, cập nhật SHA-256 và model ID trong
`backend/catalog.py`, kiểm thử lại trước khi deploy. Metadata đi kèm ghi nguồn,
checksum, tiền xử lý và độ khớp PyTorch/ONNX. Không đưa dataset hay `.pt` vào
repo deploy. Mã SLARDA EEG được trích từ workspace `SlardaEEG/models.py`, bản
EEG-only phát triển từ `Slaada/`. DINOv3 giữ [giấy phép của Meta](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
