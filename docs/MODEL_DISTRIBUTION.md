# Quyền phân phối image chứa trọng số

Trạng thái: **chưa xác nhận quyền phân phối public**. Repo `leetaan05/deploy`
đang private khi kiểm tra. Việc có file ONNX trong repo không tự chứng minh quyền
phát hành trọng số, mã nguồn hoặc dữ liệu lên Docker Hub public.

Image chỉ đóng gói ba artifact đang dùng production:

| Model | ONNX SHA-256 |
| --- | --- |
| slarda-subject | `8257d5b1006e7acb08e56cbb922603ce3d798b5b1ab3ce977254777f1f4d57ca` |
| source-subject | `211158d81af811af240b776c43f0291b3c36ef4cbab130f2a90bde318316dcc6` |
| cnn-source | `b52c50097fe98800130d7c83385fa432548d818f03a27fcedcc49ab9a61144b1` |

Chủ sở hữu cần xác nhận quyền phát hành mã nguồn liên quan và từng ONNX/checkpoint,
các nghĩa vụ giấy phép/ghi công từ nguồn mã, và điều kiện sử dụng dữ liệu huấn luyện.
Ghi lại cơ sở xác nhận (tên giấy phép, link hoặc văn bản cho phép) trong tài liệu này
trước khi bật `PUBLIC_MODEL_DISTRIBUTION_APPROVED=true` ở GitHub Actions Variables.
Nếu có nghĩa vụ kèm LICENSE/NOTICE, bổ sung các file đó vào image trước khi phát hành.

DINOv3, `.pt`, dataset, EEG người thật và secrets bị loại khỏi build context bằng
allowlist `.dockerignore`. File mẫu duy nhất là EEG tổng hợp có sẵn, không phải
dữ liệu bệnh nhân. Không thay đổi hay train lại model trong quy trình CI/CD này.

Build/test local và CI của repo private có thể thực hiện trong khi chờ xác nhận.
Workflow release sẽ báo lỗi và dừng trước login/push khi cờ phê duyệt chưa bật.
Không cần điền token vào source code hay gửi token trong chat.
