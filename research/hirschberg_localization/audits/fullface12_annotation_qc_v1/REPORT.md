# QC 12 ảnh full-face vừa chấm

12/12 accepted; 12 người. Visibility: {'visible': 48}. Không có lỗi schema/tọa độ/ROI/hash.

FaceMesh proposal chứa cả hai tâm visible: 24/24 mắt; chứa hai iris endpoints: 24/24. Đây là containment trên 12 ảnh mới, không phải IoU/độ chính xác bbox hoặc độ chính xác CNN.

Đã có 24/24 cặp iris endpoints. Tool center không có scale_valid; không tự nâng thành scale GT đã xác nhận.

7 mắt có pupil/reflex trùng tọa độ; giữ nguyên annotation. Không suy ra nhãn normal, không tự sửa hoặc loại. Danh sách trong summary.json.

1035 file bảo vệ không đổi; raw log giữ nguyên. Chưa chia split, train, sửa crop/model hoặc dùng test.

## Overlay

Ảnh hiển thị ROI người chấm: orange bbox FaceMesh, cyan pupil, yellow reflex, green iris endpoints. Tọa độ nguồn giữ nguyên; overlay chỉ phục vụ review.

## Tiếp theo

Hoàn tất 9 iris train Pedseye. Sau đó review bbox riêng mỗi mắt và scale_valid cho 12 ảnh mới, khóa split theo người trước khi train. Disease labels tiếp tục unknown.
