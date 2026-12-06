# CNN + geometry trên 12 người full-face mới

12 người mới đã được giữ riêng với role `reference_eval_only`, training_eligible=false. Đây là đánh giá tham khảo của CNN chưa train trên họ; cohort đã được dùng để annotation/review detector nên không gọi là external test hoàn toàn chưa xem. Các split cũ không đổi.

Model giữ nguyên `eye_crop_192_v1/best.pt`. So sánh hai adapter từ proposal FaceMesh độc lập gốc; không dùng bbox, ROI người chấm hoặc tâm GT để tạo crop. Half control sử dụng ROI hai mắt tự động rồi chia đôi. Iris GT chỉ dùng làm thước chuẩn hóa khi đánh giá.

| Chỉ số | ROI hai mắt tự động → half | Bbox mắt FaceMesh riêng |
|---|---:|---:|
| Sai số tâm trung bình / bán kính iris | 0,2045 | 0,1029 |
| Sai số vector trung bình / bán kính iris | 0,3740 | 0,1665 |
| Sai số vector trung bình pixel nguồn | 24,8629 | 9,6554 |
| Sai số vector trung vị pixel nguồn | 7,1389 | 8,5812 |
| Cặp model dự đoán visible và trong crop | 20/24 | 24/24 |

Crop riêng tốt hơn về trung bình nhưng không cải thiện đồng đều: sai số vector chuẩn hóa theo người giảm ở 4/12 người, tăng ở 8/12 người. Hai ca duy/han đóng góp phần lớn mức giảm; median vector pixel còn tăng. Không kết luận crop riêng tốt hơn cho mọi người hoặc cho toàn bộ dataset.

Chênh lệch vector chuẩn hóa trung bình theo người (crop riêng trừ half): -0,2074. Bootstrap 10.000 lần, resample 12 người, khoảng 95% [-0,4976; 0,0302], chứa 0. Kết quả exploratory, chưa đủ căn cứ promotion policy. Không dùng crop/visibility tốt hơn đồng nghĩa sàng lọc lác tốt hơn.

Thống kê peak error bao gồm ca prediction visibility/in-crop không đạt, không lọc bỏ ca khó. Visible pairs chỉ là output kỹ thuật chưa hiệu chuẩn, không phải auto-accept hoặc sensitivity. Không có nhãn bệnh được xác nhận để đánh giá classifier trên 12 người này.

## Trạng thái sau vòng đánh giá

- 12 người mới được giữ riêng để đánh giá, không thêm vào train.
- Half-crop cũ trên nguồn bilateral/periocular và model/classifier vẫn giữ nguyên.
- Crop FaceMesh cho full-face là adapter nghiên cứu; chưa đổi crop mặc định hoặc train lại.
- Với full-face, detector thất bại phải báo INCONCLUSIVE; không fallback sang nửa ảnh toàn mặt rồi coi là đầu vào mắt hợp lệ.
- 8 tests adapter/coordinate QC PASS; hash model và các file được bảo vệ không đổi. Chi tiết verification.json.

Hướng tối ưu tiếp theo cần thiết kế thí nghiệm train trên nguồn development có crop độc lập nhất quán. Không nên train thêm 12 người này ngay sau khi dùng họ so policy rồi tiếp tục gọi họ là unseen. Dữ liệu đã có 9 iris train Pedseye bổ sung; có thể dùng snapshot mới cho metric của thí nghiệm train sau khi protocol được chốt, không sửa retrospective reports trước.
