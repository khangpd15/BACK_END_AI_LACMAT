# Pilot QC bbox độc lập

16 mắt ưu tiên từ error review: 12 validation, 4 train nguồn mới. Đây là một tập con chọn theo lỗi, không đại diện cho crop success toàn dataset. Không train từ batch này hoặc đổi split.

Tool `scripts/hirschberg_eye_bbox_review.py` hiển thị ảnh nguồn và khung half-crop hiện tại (xanh dương nét đứt). Pupil/reflex GT, iris endpoints và dự đoán CNN đều ẩn khi vẽ bbox. Không chỉnh các tâm hoặc ảnh. Không dùng tọa độ GT để tạo/sửa khung.

Vẽ khung bao toàn bộ **mắt được chỉ định OD/OS**, gồm hai khóe mắt, vùng mí và iris nhìn thấy, thêm một khoảng đệm nhỏ. Không chấm rìa pupil/iris. Giữ tỷ lệ ảnh; không cố sửa biến dạng ảnh nguồn bằng bbox. Chọn trạng thái **crop hiện tại**: OK, cần chỉnh, hoặc chưa chắc. Cần bbox cho OK/cần chỉnh; chưa chắc có thể bỏ bbox nhưng phải ghi lý do. Nếu crop hiện tại hợp lý, vẫn vẽ bbox mắt đề xuất để so framing.

Log append-only mới: `processed/hirschberg_eye_bbox_reviews_pilot_v1.jsonl`, key gồm ảnh + mắt. Mở lại tự bỏ qua các mắt đã lưu; Skip không ghi. Khung dùng tọa độ pixel nguồn, cạnh phải/dưới exclusive.

Sau khi lưu, tool chỉ ghi kết quả kiểm tra tâm GT có nằm trong bbox hay không; thông tin này không hiển thị để dẫn hướng bbox. Bbox không chứa GT vẫn được giữ để phân tích crop failure hoặc vấn đề annotation. Không tự sửa/chuyển khung, không đưa thẳng vào trainer.

```powershell
.\.venv312\Scripts\python.exe scripts/hirschberg_eye_bbox_review.py
.\.venv312\Scripts\python.exe scripts/hirschberg_eye_bbox_review.py --check
```

Hoàn tất pilot: audit chất lượng bbox, tọa độ/inclusion và tỷ lệ khung. Nếu thí nghiệm crop được chốt sau đó, cần bbox/detector độc lập áp dụng nhất quán cho đầy đủ train/validation, transform rõ ràng và kế hoạch đánh giá trước train. Pilot được chọn từ lỗi validation, không là external test hay lý do promotion model.
