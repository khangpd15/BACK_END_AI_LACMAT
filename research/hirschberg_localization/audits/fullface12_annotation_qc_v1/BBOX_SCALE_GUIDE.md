# Review bbox và iris scale: 12 ảnh / 24 mắt

Chạy `scripts/hirschberg_fullface12_bbox_scale_review.py`; log riêng `processed/hirschberg_fullface12_bbox_scale_reviews_v1.jsonl`. Split vẫn để trống; không tạo crop train hoặc sửa model/annotation cũ.

Mỗi mắt có hai bước:

1. **BBox:** xem mắt được chỉ định OD/OS. Orange là proposal FaceMesh; green là khung được chọn. Khung phải chứa cả hai khóe mắt, phần mắt nhìn thấy và một khoảng đệm nhỏ. Chọn **BBox proposal OK** nếu đúng; nếu cần kéo lại khung, tool chọn **BBox adjusted by reviewer**. Nếu không xác định được khung đáng tin, chọn **BBox uncertain** và ghi lý do. Điền reviewer rồi bấm **Confirm bbox / review iris**.
2. **Iris:** bbox đã khóa. Tool hiện lại hai rìa iris đã chấm. Chọn **Iris scale VALID** nếu nhìn rõ và đúng rìa mống mắt; nếu cần sửa, chọn Image-left/Image-right iris edge rồi click. Không chọn rìa đồng tử. Chọn **INVALID** khi không đo được; **UNCERTAIN** khi chưa chắc và ghi lý do. Bấm **Save eye review / next**.

Nếu khung/endpoints cũ đúng, chỉ xác nhận, không cần chấm lại. Skip không ghi và lần mở sau vẫn còn mắt chưa lưu. OD/OS là phải/trái của người được chụp, không phải phía màn hình. Ảnh vẫn hiển thị theo orientation đã xác nhận.

Tâm pupil/reflex được ẩn và không thể chỉnh trong tool này. Reviewer đã từng chấm tâm trong batch trước nên không gọi đây là annotation hoàn toàn blinded; proposal FaceMesh đã sinh độc lập trước đó. Bbox không bị ép chứa GT và không bị sửa theo GT.

Preflight: 8 tests PASS; GUI smoke PASS, không ghi review; 24 mắt pending. Không tự dùng endpoints hợp lệ hình học như scale_valid trước quyết định người review.
