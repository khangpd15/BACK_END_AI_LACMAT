# Batch review mới

## Batch 1: 12 ảnh full-face

Dùng tool existing `scripts/hirschberg_review_tool.py`, manifest `new_fullface_review_manifest.csv`, log riêng `processed/hirschberg_fullface12_localization_reviews_v1.jsonl`.

1. Điền annotator. Subject ID đã khóa theo 12 người xác nhận; split chưa chọn.
2. Bật **Select eye region**, kéo khung bao cả hai mắt, hai khóe mỗi mắt và khoảng đệm nhỏ. Tắt chế độ kéo sau khi chọn. Tích **Region contains both eyes** nếu đúng. Đây là ROI hai mắt, chưa phải hai bbox mắt riêng biệt.
3. Xác nhận orientation unmirrored/mirrored và Capture view frontal/off_axis theo ảnh nguồn. OD/OS là mắt phải/trái của người được chụp.
4. Chọn từng mục od_pupil, od_reflex, os_pupil, os_reflex rồi click tâm tương ứng. Chấm tâm đồng tử, không thay bằng tâm mống mắt. Dùng bánh xe để zoom nếu cần.
5. Nếu điểm không thấy rõ, chọn occluded hoặc not_visible thay vì đoán. Với reflex nhìn rõ, xác nhận identified cho đốm của nguồn sáng chính; ca nhiều đốm chưa phân biệt được chọn ambiguous và ghi notes.
6. Iris endpoints optional có thể để trống. Chưa phải batch xác nhận scale riêng. Tên normal/unknow không tự thành nhãn bệnh.
7. Save/next khi hoàn tất; các điểm lưu theo tọa độ ảnh gốc. Không sinh crop train hoặc thay split tự động.

## Batch 2: 9 train Pedseye thiếu iris

Chạy `.venv312/Scripts/python.exe scripts/hirschberg_pedseye_missing_scale_review.py` khi xong batch đầu. Log riêng `processed/hirschberg_iris_scale_pedseye_missing9_v1.jsonl`. Chỉ 9 train; val/test không đưa vào batch. Pupil/reflex cũ chỉ đọc.

Mỗi mắt chọn hai rìa ngang mống mắt rồi tick scale valid nếu nhìn rõ cả hai rìa. Nếu bị che hoặc không chắc, giữ invalid và ghi lý do; không đoán. Không chấm rìa đồng tử thay rìa mống mắt.

Preflight: 14 tests PASS; hai GUI smoke PASS và không ghi review trong smoke. Không train, sửa model, source image, center annotation cũ hoặc split cũ.
