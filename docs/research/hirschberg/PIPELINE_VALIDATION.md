# Cải tiến pipeline theo sáu yêu cầu

Ngày: 15/10/2026. Căn cứ: README, introduction và yêu cầu trực tiếp của chủ dự án.

## 1. Chuẩn hóa đầu vào

Web dùng FaceMesh, detector cặp mắt hoặc ROI detector đóng băng khớp SHA của ảnh đã biết. Không suy cặp mắt bằng tỉ lệ khung hình rồi chia ảnh làm hai nửa. CLI/service cũng bỏ fallback chia đôi/nhân đôi một crop, thêm tham số orientation/fixation và detector cặp mắt. Service từ chối khi không phát hiện cặp mắt hoặc thấy nhiều mặt; landmarks do caller cung cấp phải có đủ iris landmarks.

Web lưu `input_contract`: hệ tọa độ pixel ảnh lưu; ánh xạ `image_left/image_right` sang OD/OS khi biết mirror, nếu không thì null. Thiếu điểm/ROI, điểm ngoài ROI, visibility occluded/not_visible, nhiều mặt hoặc EXIF transform chưa chuẩn hóa đều chặn phân loại. Không xoay ảnh âm thầm vì sẽ làm lệch tọa độ annotation. Người dùng chuẩn hóa ảnh có EXIF rồi tải lại. Head visibility hiện chưa đáng tin: gate chỉ chặn trạng thái model báo bị che, không chứng minh mọi ca che khuất đã được phát hiện.

Các detector/ROI vẫn là đề xuất; chưa có model riêng ước lượng gaze, head pose 3D hoặc phát hiện mọi che khuất. Với ảnh đã biết, ROI đóng băng giúp giữ preprocessing tương thích classifier nhưng báo cáo đó không phải phép đo khả năng detector trên ảnh mới.

## 2. Đánh giá localizer riêng

`validation_metrics.py` tính khoảng cách Euclid pupil/reflex theo pixel ảnh gốc, chia cho **đường kính iris của tham chiếu review**, không dùng scale model để tự chấm model. Báo mean/median/P95, số target nhìn thấy, số target bỏ sót và số proposal trên target bị che/không thấy. Tách bên ảnh và loại điểm; phân tầng theo input kind, orientation, độ sáng; kính/camera/fixation không có metadata được ghi `unknown`.

Chỉ dùng review `decision=reviewed`, `coordinate_space=stored_source_pixels`, điểm visible. Thứ tự ưu tiên là log append-only sau snapshot `reviews.latest.json`; nối ảnh qua SHA256 và image_id của manifest. Nhãn lớp được bác sĩ công nhận không tự cung cấp tọa độ ground truth. Các trường scale đang là review iris endpoints; chưa đo inter-rater reliability.

## 3. Đo lỗi định vị truyền sang phân loại

Thí nghiệm cặp trên cùng ảnh, cùng checkpoint/crop/iris/khe mi: nhánh A dùng pupil/reflex dự đoán, nhánh B thay đúng hai loại điểm bằng review. Báo số đổi lớp, sai→đúng, đúng→sai, thay đổi score và confusion matrix có cột abstain.

Đây là can thiệp offline để tách ảnh hưởng pupil/reflex. Hai nhánh bỏ qua capture/QC như nhau, vẫn giữ lỗi geometry/crop thiếu của classifier. Không đưa kết quả oracle vào runtime; không coi đây là hiệu năng end-to-end, cũng không đo toàn bộ lỗi iris/ROI. Không chọn threshold hoặc huấn luyện trên kết quả này.

## 4. Ground truth và chống rò rỉ

Chấp nhận xác nhận của chủ dự án ngày 15/10/2026: nhãn lớp trong `clear_images_20261010_strict` đã được bác sĩ công nhận. Đóng băng manifest mới theo hash, giữ bản sao trùng riêng; lỗi nếu cùng hash có hai nhãn khác nhau. Không sửa ảnh gốc hay log review.

Audit classifier snapshot và pupil deploy snapshot cho thấy 112/115 ảnh có train exposure; 3 ảnh chưa rõ. Tất cả hiện không đủ điều kiện test độc lập. Kiểm tra trùng subject khi có metadata; không tự tạo subject ID từ tên file. Việc thiếu trùng ở hai snapshot chưa chứng minh độc lập với tất cả checkpoint upstream/ảnh gần trùng/lịch sử chọn model.

## 5. Hiệu chuẩn, abstention và độ tin cậy

Đã có hàm temperature scaling chọn temperature bằng NLL trên calibration riêng, threshold khai báo trước bằng CLI; test không chọn temperature. Báo NLL, Brier, ECE 10 bins, reliability bins, coverage/risk theo threshold, sensitivity/specificity trên ca có phân loại, tỷ lệ nhận đúng trên **toàn bộ** ca và tỷ lệ abstain từng lớp. `null` khi mẫu số bằng 0; không quy abstain thành normal.

Chưa fit calibration cho checkpoint hiện tại: dữ liệu đang có không đủ cohort độc lập. Không tách ngẫu nhiên các ảnh đã train để tạo test giả. Cần cohort calibration và test chưa dùng train/select bất kỳ thành phần nào; tách người, xác minh capture/fixation, hash và lịch sử model. Người chuẩn bị dữ liệu phải kiểm tra `training_exposed=false` và `exposure_audit_complete=true`; đây là xác nhận audit có trách nhiệm, không phải cờ để bỏ qua kiểm tra. Công cụ kiểm tra tiếp trùng SHA/subject giữa cohort và danh sách train đã biết.

JSON calibration/test là mảng record, mỗi record gồm:

```json
{
  "sha256": "sha256-cua-anh",
  "subject_id": "ma-nguoi-da-xac-minh",
  "truth": "normal",
  "scores": {"normal": 0.8, "esotropia": 0.1, "exotropia": 0.1},
  "gate_passed": true,
  "training_exposed": false,
  "exposure_audit_complete": true
}
```

Score phải lấy từ cùng bộ checkpoint và preprocessing đóng băng, không từ nhiều model/fallback trộn chung; ca gate fail vẫn có record với `gate_passed=false`, `scores=null` nếu classifier không được gọi. Calibration cần score đủ ba lớp. Output calibration là artifact offline, không tự bật xác suất hiệu chuẩn trong UI.

## 6. HUMAN_REVIEW

Web và service giữ `clinical_diagnosis=null`, `requires_human_review=true`. Đầu ra có đề xuất lớp dùng `HUMAN_REVIEW`; thiếu điều kiện dùng `INCONCLUSIVE`. CLI vẫn giữ `predictedClass` cho tương thích schema, nhưng đây là proposal, không phải chẩn đoán. Caller trước đây kiểm tra `status=PREDICTED` cần đổi sang `HUMAN_REVIEW`. Model score chưa hiệu chuẩn không được coi là xác suất bệnh.

## Chạy lại

Chạy tại thư mục gốc; dùng tên output mới để không ghi đè lịch sử:

```powershell
.\.venv312\Scripts\python.exe -B scripts/validate_hirschberg_pipeline.py --output reports/pipeline_validation_new --run-inference
```

Bỏ `--run-inference` để chỉ lập manifest/audit. Khi đã có cohort độc lập đã audit:

```powershell
.\.venv312\Scripts\python.exe -B scripts/validate_hirschberg_pipeline.py --output reports/calibration_new --calibration-json path/to/calibration.json --test-json path/to/test.json --threshold 0.7
```

Không dùng ví dụ một record phía trên làm dữ liệu kiểm định thật. Báo cáo thực chạy và các giới hạn nằm trong `reports/pipeline_validation_20261015_v2/`.
