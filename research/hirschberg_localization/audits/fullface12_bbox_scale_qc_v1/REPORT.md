# QC bbox và iris fullface12

12/12 ảnh, 24/24 mắt review xong. Bbox: {'adjusted': 24}; scale: {'valid': 24}.

24/24 bbox chứa đủ tâm visible; 24 bbox chứa hai iris endpoints valid. Cờ cần xem lại: 0.

IoU trung bình FaceMesh proposal độc lập với bbox sau review: 0.7816. Đây là tham chiếu có hỗ trợ proposal, reviewer từng chấm tâm; không phải blind test, CNN accuracy hay performance toàn dataset.

Endpoints được sửa: 0 mắt. Snapshot fullface12 riêng gồm 12 ảnh, 24 mắt valid; không nhập vào snapshot scale train cũ khi chưa khóa split.

1073 file được bảo vệ không đổi; không train, sửa split, crop mặc định, model hoặc center annotation.

## Cờ QC

[]

## Tiếp theo

Khóa mục đích/split của 12 người mới trước khi train. Nếu dùng làm kiểm tra trên nguồn full-face, không train những người đó. Thí nghiệm crop phải có policy độc lập và nhất quán trên nguồn crop cũ lẫn full-face; không dùng GT tạo crop inference. Nhãn bệnh vẫn unknown.

Overlay: orange proposal FaceMesh, green bbox người review, cyan pupil, yellow reflex, magenta iris edges. Overlay dùng ROI cũ để hiển thị, không sửa ảnh nguồn.
