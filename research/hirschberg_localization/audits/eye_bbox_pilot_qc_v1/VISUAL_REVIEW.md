# Kiểm tra ảnh đối chiếu sau khi lưu bbox

QC tọa độ không thay thế kiểm tra khung có chứa đủ mắt và hai khóe mắt.

- `processed/cropped_img_localization_train_v1/unknow_jan.png`, OS, overlay `13_train_os.png`: khung đề xuất có vẻ quá sát hoặc cắt khóe mắt bên phải của panel đã canonical flip. Cần kiểm tra lại độ bao phủ giải phẫu trước khi dùng làm tham chiếu crop. Đây là nhận xét sau khi thấy GT; không sửa bbox người chấm hay center annotation.
- Các ảnh nguồn cũ có hình mắt kéo dài theo chiều dọc. Crop nhỏ hơn vẫn giữ biến dạng có sẵn; không tự sửa tỷ lệ ảnh hoặc tọa độ.

Đây là kiểm tra trực quan một số ảnh đối chiếu, không phải duyệt giải phẫu toàn bộ 16 mắt. Không có kết quả CNN trên crop mới và chưa có bằng chứng cải thiện accuracy.
