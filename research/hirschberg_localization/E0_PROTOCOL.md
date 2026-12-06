# E0: kiểm soát backend và ngân sách train

Đối chiếu dữ liệu cũ với dữ liệu cũ cộng 25 người mới, trước khi thử loss dành cho vector pupil–reflex. Hai model là thí nghiệm localization; ảnh mới chưa có nhãn bệnh nên không dùng để train classifier.

Run: `runs/e0_matched_cpu_steps_seed42_v1/`. `protocol.json` ghi cấu hình và SHA-256 trước khi train; `completion.json` chỉ xuất hiện khi cả hai nhóm đã chạy đủ ngân sách và kiểm tra toàn vẹn thành công.

| Thiết lập | Dữ liệu cũ | Dữ liệu cũ +25 |
|---|---:|---:|
| Ảnh train | 109 | 134 |
| Eye crops train | 218 | 268 |
| Ảnh validation | 23 | 23 |
| Seed | 42 | 42 |
| Batch | 8 | 8 |
| Optimizer updates | 1.120 | 1.120 |
| Tổng lượt eye crop | 8.960 | 8.960 |

Hai nhóm dùng cùng trọng số khởi tạo, CPU, bốn threads, deterministic algorithms, kiến trúc tiny_unet_eye_v3, Adam lr=0.001 và loss gốc spatial cross-entropy + 0.1 visibility cross-entropy. Không thêm vector loss hoặc augmentation trong E0.

Sampler xáo trộn từng lượt đi hết dataset và nối phần cuối với lượt kế tiếp để batch luôn đủ 8. Không bỏ mẫu và không dùng batch thiếu. Vì chính sách này khác cách chia epoch của hai run lịch sử, E0 là phép so sánh chung mới; không thể quy toàn bộ khác biệt với run lịch sử cho CPU/CUDA.

Mốc chính là update 1.120. Các mốc 280/560/840/1.120 đều được lưu và đánh giá ở cả hai nhóm. `best.pt` chỉ là kết quả phụ trong thư mục thí nghiệm mới, không thay thế model cũ. Hai chỉ số chính:

- Sai số vector reflex trừ pupil trên cùng 42 mắt có đủ hai điểm visible, theo pixel ảnh nguồn.
- Sai số vector chia bán kính mống mắt trên cùng 29 mắt có scale annotation hợp lệ.

Đồng thời báo lỗi pupil/reflex trên tập paired, lỗi tâm trên toàn bộ điểm visible, số vector dự đoán bằng zero dù GT khác zero và số lượt ảnh cũ/ảnh mới đã được train. Khoảng tin cậy bootstrap lấy mẫu theo subject, mô tả bất định lấy mẫu validation của hai model cố định; không đo biến thiên giữa các seed hoặc độ chính xác lâm sàng.

Không chạy inference trên test trong E0, không dùng đầu ra mới cho classifier, không sửa annotation, không thay checkpoint của run trước. 701 file được kiểm tra hash trước/sau. Ba cặp tâm trùng đã được người chấm xác nhận vẫn giữ nguyên.

Lệnh chạy đã dùng:

```powershell
.\.venv312\Scripts\python.exe scripts/hirschberg_e0_matched_control.py --output research/hirschberg_localization/runs/e0_matched_cpu_steps_seed42_v1 --steps 1120 --milestone 280 --seed 42 --threads 4
```

Script từ chối ghi đè thư mục tồn tại. Sau khi run hoàn tất:

```powershell
.\.venv312\Scripts\python.exe scripts/report_hirschberg_e0_control.py --run research/hirschberg_localization/runs/e0_matched_cpu_steps_seed42_v1
```

Báo cáo cuối: `runs/e0_matched_cpu_steps_seed42_v1/REPORT.md`.
