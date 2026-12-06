# QC iris 9 train Pedseye

9/9 ảnh hoàn tất, 18/18 mắt scale valid; 0 invalid. Kiểm tra hash, endpoints, radius và phía mắt đều đạt. Cờ diagnostic: 0.

Pedseye hiện có 55/55 ảnh train/val đã review iris; 95 mắt có scale valid. Reviewed không có nghĩa mọi mắt đều valid; giữ nguyên cờ invalid.

Snapshot mới gộp 94 ảnh, 144 mắt valid từ log cũ, added25 và missing9. Log/snapshot trước giữ nguyên. Không gộp scale tùy chọn chưa xác nhận của fullface12.

12 ảnh test Pedseye chưa review iris được giữ nguyên và không dùng ở bước development này.

1054 file được bảo vệ không đổi; chưa train, sửa split, crop, checkpoint hoặc classifier.

## Tiếp theo

Fullface12 đã có center và optional iris endpoints. Cần xác nhận scale_valid và bbox mắt trước khi dùng làm tham chiếu detector; chưa khóa split nên chưa training-ready. Không cần chấm lại 4 tâm hoặc endpoints đã lưu nếu đúng.

Overlays: pupil cyan, reflex yellow, iris endpoints green. Đây là diagnostic annotation, không phải CNN prediction hoặc nhãn bệnh.
