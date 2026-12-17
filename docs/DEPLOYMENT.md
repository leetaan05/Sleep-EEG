# Triển khai SleepCare trên Vercel

> Tài liệu này ghi cấu hình **Vite + Python Function trước khi chuyển container**.
> Nhánh CI/CD hiện dùng `framework: container` và tắt Git auto-deploy; các bước
> hiện hành nằm trong [hướng dẫn triển khai](WEB.md). Cấu hình cũ được giữ
> trong [vercel.legacy.json](vercel.legacy.json) để phục vụ rollback đã được duyệt.

Repo: https://github.com/leetaan05/deploy — branch `main`.
Nội dung website nằm ngay ở root, không đặt Root Directory thành `SleepcareWeb`.

## Cấu hình import

| Trường | Giá trị |
| --- | --- |
| Framework Preset | Vite |
| Root Directory | `./` |
| Install Command | `npm ci` |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Node.js | 22.x hoặc bản thỏa package.json |
| Python | 3.12 từ `.python-version` |
| Environment Variables | Không yêu cầu |

Import repo trong **Add New → Project**, kiểm tra các giá trị trên rồi Deploy.
Nếu repo private không xuất hiện, cấp quyền cho Vercel GitHub integration truy
cập riêng repo `deploy`, rồi import lại.

Frontend được build thành asset tĩnh; API Python chạy động trong Function.
`vercel.json` đưa các file ONNX vào backend và rewrite `/api/*` đến entrypoint
duy nhất. Production chỉ dùng FastAPI, NumPy và ONNX Runtime CPU. Ba CNN
được đóng gói; không phải tải thêm model khi cold start. DINOv3 QuickRun chỉ
dùng local, bị loại bởi cả `.vercelignore` và `excludeFiles` của Function.

Build thực tế của project báo `LAMBDA_SIZE_EXCEEDED`: 248,98 MB vượt 225 MB.
Bản sửa loại DINOv3 83,23 MiB khỏi Function, dự kiến còn khoảng 166 MB với
cùng runtime/dependencies. Kích thước chính xác cần xác nhận trong build mới.
Không dựa vào giới hạn cao hơn trong tài liệu chung để bỏ qua log thực tế.
Website gửi từng batch dưới 1 MiB, CNN 64 cửa sổ/request. Function đặt
maxDuration 120 giây, client timeout 125 giây.
`includeFiles` chỉ cho phép ba file ONNX: SLARDA subject_split, source subject_split,
và CNN baseline. Không dùng glob `backend/models/**` để kéo model lớn vào lại.
`tools`, dataset, PyTorch checkpoint, tests, docs và frontend bị loại khỏi Function.

## Xác nhận sau deploy

1. `/api/models` trả `default_model: "slarda-subject"`, ba CNN có available;
   **SLARDA + DINOv3** vẫn hiện nhưng `available: false` nên không chọn được.
2. `/api/health` trả `status: "ok"`, `model_key: "slarda-subject"`.
3. Trang **Phân tích EEG** mặc định chọn **SLARDA · SC → ST**.
4. Phân tích phiên mô phỏng, xem 24 nhãn và model tương ứng trên trang Kết quả.
5. Chọn **Source-only · SC**, phân tích lại, kiểm tra model trên kết quả đổi đúng.
6. Lưu báo cáo hoặc xuất CSV; thử một file `.npy` hợp lệ của bạn.

Kiểm thử local và GitHub CI không thay thế xác nhận runtime trên tài khoản
Vercel. Bản mã này đã được chuẩn bị cho import; URL production chỉ có sau khi
người dùng Deploy thành công.

## Khi có lỗi

- API trả 404: xác nhận Root Directory `./`, dùng nguyên `vercel.json` trong repo.
- API 503: xem Function logs, kiểm tra các ONNX có trong bundle và checksum.
- Lỗi build Python: dùng Python 3.12; không cài requirements của thư mục training.
- Lỗi includeFiles: phải là chuỗi glob, không phải mảng đường dẫn.
- Lỗi dung lượng: deploy commit mới nhất; nếu Redeploy thủ công, bỏ chọn
  **Use existing Build Cache**. DINOv3 không được đóng gói trong Function.
- Lỗi file EEG: chỉ nhận NPY đúng kênh, tần số và hình dạng mô tả trong README.

Tài liệu chính thức: [Python Runtime](https://vercel.com/docs/functions/runtimes/python).
