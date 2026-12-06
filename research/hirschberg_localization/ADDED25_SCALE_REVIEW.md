# Review iris scale cho 25 ảnh bổ sung

Tool dùng lại giao diện iris đã có, chỉ chọn 25 ảnh/25 người bổ sung từ snapshot đóng băng. Bốn tâm pupil/reflex chỉ đọc. Nhãn bệnh vẫn unknown; tất cả ảnh vẫn ở train.

```powershell
.\.venv312\Scripts\python.exe scripts/hirschberg_added25_scale_review.py
```

Mỗi mắt: chọn `od_iris_left`, `od_iris_right`, `os_iris_left`, `os_iris_right`, rồi chấm hai rìa ngang **mống mắt**, không phải rìa đồng tử. Left/right theo tọa độ ảnh. Chỉ tick scale hợp lệ khi nhìn rõ hai rìa; nếu không rõ, để unchecked và ghi chú. Bốn tâm cyan/yellow không sửa được.

Nhập annotator; ghi notes nếu crop thiếu ngữ cảnh, tâm khó thấy, nhiều điểm sáng hoặc không chắc scale. Có thể dùng `crop: ok` hoặc `crop: needs_review; ...` để tổng hợp QC sau. Lượt này chỉ ghi scale và ghi chú; không đổi bbox, resize ảnh hoặc annotation center.

Log append-only riêng: `processed/hirschberg_iris_scale_added25_reviews_v1.jsonl`. Log iris cũ giữ nguyên để các thí nghiệm trước vẫn tái lập được. Mở lại tool tự bỏ qua ảnh đã lưu; Skip không ghi dữ liệu. Sau khi review xong phải kiểm tra log và tạo snapshot scale mới trước thí nghiệm, không tự ghi đè snapshot cũ.

```powershell
.\.venv312\Scripts\python.exe scripts/hirschberg_added25_scale_review.py --check
```

Kiểm tra ban đầu: 25 pending, 25 train, 0 val/test; 4 tests PASS; GUI smoke PASS ngoài sandbox và không ghi annotation. Nếu chạy từ Codex sandbox gặp lỗi Tcl/Tk mặc dù runtime có đủ file, cần chạy GUI trong môi trường desktop. Không cài package mới.

Các ca crop/localization ưu tiên đã có trong `audits/localization_error_review_v1/REPORT.md` và 16 overlays. Không dùng tâm GT để tạo crop inference.
