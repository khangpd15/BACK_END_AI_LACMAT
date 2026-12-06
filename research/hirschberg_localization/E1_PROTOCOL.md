# E1: thử loss vector, giữ nguyên inference

So sánh E1 với nhóm `added25` của E0. Cả hai dùng cùng 134 ảnh train/268 eye crops, cùng 23 ảnh validation, trọng số khởi tạo đã lưu của E0, seed 42, CPU/bốn threads, batch 8, Adam lr=0.001, 1.120 updates và 8.960 lượt eye crop. Kiểm tra chuỗi batch và số lượt từng eye crop phải khớp E0.

Chỉ thay objective training:

```text
L = spatial_cross_entropy + 0.1 * visibility_cross_entropy
    + 0.25 * masked_vector_huber
```

Loss vector lấy kỳ vọng tọa độ (x,y) của spatial softmax, temperature=1.0. Vector là reflex trừ pupil. Ground truth dùng tọa độ chấm gốc qua phép crop/flip/letterbox hiện có, với sx/sy thực sau làm tròn resize. Không dùng centroid của Gaussian target làm GT. Sai số hai thành phần chia 2,5 pixel heatmap (sigma Gaussian đã dùng), rồi Smooth L1 beta=1, trung bình trên các thành phần của mắt đủ hai tâm visible.

Occluded/not_visible không được dùng cho vector loss. Vector GT bằng zero vẫn được supervise; không sửa các cặp tâm trùng đã xác nhận. Hệ số/temperature/scale giữ cố định, không thử nhiều giá trị rồi chọn theo validation.

Kiến trúc tiny_unet_eye_v3, preprocess, decoder argmax và cách tính geometry không đổi. Soft expectation chỉ dùng để truyền gradient khi train; có thể không khớp vị trí argmax, nên đánh giá cuối phải qua decoder gốc.

Mốc chính 1.120; các mốc phụ 280/560/840/1.120. Đánh giá raw vector trên 42 mắt GT-visible và vector / bán kính iris trên 29 mắt có scale hợp lệ. Báo cả lỗi pupil/reflex trên cùng paired set, lỗi tâm toàn bộ điểm visible, collapse vector, dự đoán ở biên heatmap và visibility confusion.

Không dùng test, không train classifier, không đổi disease label, annotation, dữ liệu gốc hoặc checkpoint đã có. Bảo vệ hash 701 file gốc và toàn bộ kết quả E0. E1 là thí nghiệm một seed; không tự động thay model đang dùng.

```powershell
.\.venv312\Scripts\python.exe scripts/hirschberg_e1_vector_control.py --output research/hirschberg_localization/runs/e1_added25_vector_huber_seed42_v1
```

Script từ chối ghi đè thư mục run tồn tại. Protocol và hash được ghi trước optimizer update đầu tiên. Checkpoint có optimizer, sampler và torch RNG state; `completion.json` chỉ được ghi sau khi hoàn tất và xác nhận batch/exposure khớp E0.
