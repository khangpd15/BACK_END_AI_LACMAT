# QC iris scale của 25 ảnh mới

Đã review 25 ảnh/25 người: 31/50 mắt có scale hợp lệ; 19 mắt giữ invalid. Không điền scale thay người review.

Hai mắt valid: 8 ảnh; không có mắt valid: 2 ảnh. Cờ cần review thêm: 0 mắt.

Iris diameter trên đầu vào 192: median 50.43 px, range 39.75–57.22 px. Chưa có bằng chứng iris quá nhỏ là nguyên nhân chính; không loại trừ blur hoặc gần nhau giữa hai tâm.

Không có ghi chú crop: chưa thể coi đây là xác nhận crop/bbox đạt QC. Scale validity là một quyết định riêng.

## Metric trên 31 mắt có scale — train-only

| Model | Pupil / iris | Reflex / iris | Vector / iris |
|---|---|---|---|
| baseline | 0.278440 | 0.218102 | 0.288753 |
| cap10_seed2026 | 0.081286 | 0.053592 | 0.103162 |
| cap10_seed42 | 0.097635 | 0.045174 | 0.096115 |
| cap10_seed7 | 0.088616 | 0.062928 | 0.121762 |
| uniform_seed2026 | 0.080991 | 0.043390 | 0.092339 |
| uniform_seed42 | 0.075927 | 0.048113 | 0.089356 |
| uniform_seed7 | 0.066006 | 0.042845 | 0.078437 |

Cùng 31 mắt ở tất cả model. Không so trực tiếp mean pixel của 50 mắt với normalized mean của 31 mắt; subset valid có thể bỏ các ca khó. Baseline không train 25 ảnh bổ sung, nhưng nguồn này đã được xem trong phát triển; không coi là test mới.

Snapshot scale mới có 85 ảnh (giữ nguyên 60 ảnh cũ + 25 ảnh mới). Log/snapshot/checkpoint trước không đổi. Dùng --scales với scale_snapshot.jsonl cho phân tích mới; không thay mặc định của script cũ.

Bước tiếp theo: review bbox/crop bằng một quy ước riêng, độc lập với tâm GT; chốt thí nghiệm crop trước khi train. Không sửa algorithm/architecture/loss trong lượt QC này.

988 file bảo vệ không đổi. Không train, dùng test, sửa centers/classifier hoặc suy nhãn bệnh.

## Kiểm tra selection bias của tập con scale hợp lệ

Cả 4 mắt train được ưu tiên vì lỗi geometry lớn trong queue trước (jan OS, jaj OD, jai OS, jaa OS) đều scale_valid=false. Giữ các ca này trong training/error analysis; không impute radius hoặc tự nâng valid.

Đối chiếu cùng đơn vị heatmap px giữa 31 mắt valid và 19 mắt invalid (không cần iris radius):

| Model | Vector heat px: 31 valid | Vector heat px: 19 invalid |
|---|---|---|
| baseline | 6.825605 | 5.725611 |
| cap10_seed2026 | 2.505640 | 3.564939 |
| cap10_seed42 | 2.336454 | 3.809200 |
| cap10_seed7 | 2.939707 | 4.270258 |
| uniform_seed2026 | 2.254611 | 2.629111 |
| uniform_seed42 | 2.160884 | 3.429115 |
| uniform_seed7 | 1.905022 | 3.184952 |

Đây là phân tích mô tả, không chứng minh quyết định valid/invalid gây sai số. Không lấy normalized mean của 31 mắt làm kết quả của toàn bộ nguồn mới.
