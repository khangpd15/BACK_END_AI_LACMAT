# Kết quả và bước tiếp theo

Đã xác nhận19/19 mắt.8 bbox mới hợp lệ về bounds và đều chứa các GT-visible
centers của candidate.6 crop giữ nguyên;5 mắt không yêu cầu sửa crop.
14 pupil được chấm visible;1 not_visible;4 không yêu cầu chấm pupil.

Tạo candidate labels riêng từ157 ảnh development, giữ134 train/23 val.
14 target pupil train thay đổi sau khi giữ lại ca jak OD mâu thuẫn; bao gồm
2 thay đổi visibility. Refex, lớp, subject ID, split và toàn bộ validation giữ
nguyên. Bbox candidates tách riêng và chưa áp dụng. Không sửa ảnh/crop gốc,
không rotate hoặc unwarp source, chưa train hoặc promote model.

Ca jak OD cần xác nhận: chọn visible nhưng notes nói không thể xác định pupil
center nếu không đoán. Vì vậy giữ old label trong candidate này, chờ xác nhận
occluded/not_visible hay visible; không tự đổi theo suy đoán.

Các dịch chuyển tâm đã xác nhận không đủ để kết luận nhãn là nguyên nhân của
mọi regression. esotropia_110 OS có lỗi CNN khoảng59.84 inputpx, trong khi dịch
chuyển GT nhỏ hơn nhiều. cuong OD (một outlier train lớn) đã được xác nhận label
plausible và crop ok ở batch QC, không có proposal sửa. Đây là các trường hợp
cần thêm dữ liệu cùng dạng khó hoặc kiểm tra model, không được xóa chỉ vì lỗi cao.

Kế hoạch pilot sau khi khép lại ambiguity:
1. Freeze snapshot labels cuối, không overwrite annotation gốc.
2. Label-only fine-tune theo cùng initial weights, input192, original CE,
   argmax, uniform plan seed31415/280 steps và matched192 control trước đó.
3. Đánh giá trên23 validation giữ nguyên, tách pupil/reflex và vector/iris;
   không dùng test/fullface12 để chọn model.
4. Crop pilot thực hiện riêng.8 human bboxes chỉ bao phủ8/268 mắt train,
   chưa là detector áp dụng được cho toàn pipeline hoặc bằng chứng nên đổi crop.

Human review có thể đã thấy nhãn cũ; không coi đây là independent blinded
ground truth hoặc clinical verification. Suspect không đồng nghĩa phải loại dữ liệu.
