# E2: giảm tỷ lệ lấy mẫu ảnh mới xuống 10%

Mục tiêu: kiểm tra một chính sách lấy mẫu, giữ loss gốc sau khi E1 không cải thiện geometry. Đối chứng chính là E0 `added25`, dùng cùng 134 ảnh train/268 eye crops và cùng 23 ảnh validation.

Giữ trọng số khởi tạo của E0, seed 42, CPU/bốn threads, deterministic algorithms, tiny_unet_eye_v3, 192px, Adam lr=0.001, batch 8, spatial CE + 0.1 visibility CE. Không dùng loss vector của E1. Crop/letterbox, decoder argmax, cách tính geometry và annotation không đổi.

Tỷ lệ được chốt trước train: mỗi lượt thứ 10 lấy một eye crop thuộc nguồn 25 ảnh mới. Các lượt khác lấy dữ liệu cũ. Tổng 1.120 updates/8.960 lượt eye crop:

| Lượt sử dụng | E0 +25 | E2 |
|---|---:|---:|
| Nguồn cũ | 7.284 | 8.064 |
| Nguồn 25 ảnh mới | 1.676 | 896 |
| Tỷ lệ nguồn mới | 18,705% | 10% |

Sampler tách chuỗi shuffle E0 thành hai hàng đợi theo metadata nguồn. Thứ tự eye crop bên trong từng nguồn là prefix của chính chuỗi E0; thay tỷ lệ và cách xen kẽ giữa hai nguồn. Mẫu chưa dùng được giữ trong queue của checkpoint. Tất cả 268 mắt đều xuất hiện, với mắt cũ 36–37 lượt và mắt mới 17–18 lượt. Không xóa hoặc thay nhãn bất kỳ ảnh nào.

Mốc chính là update 1.120; các mốc phụ 280/560/840/1.120. Cùng 42 mắt GT-visible để đo lỗi vector pixel ảnh nguồn và cùng 29 mắt scale hợp lệ để đo vector / iris radius. Báo pupil/reflex trên paired set, các ca zero vector sai, lỗi biên heatmap, visibility và outlier. best.pt chỉ là kết quả phụ.

Đây là một seed và một tỷ lệ. Lượng tiếp xúc theo nguồn và thành phần batch thay đổi cùng nhau; không thể diễn giải thành hiệu ứng thuần của tỷ lệ hoặc kết luận cho mọi seed. Validation đã được xem nhiều lần trong phát triển; không báo clinical accuracy.

Bảo vệ dữ liệu, annotation, model cũ và toàn bộ E0/E1 bằng hash. Không chạy test-set, không train classifier, không tự thay model đang dùng, không cài dependency.

```powershell
.\.venv312\Scripts\python.exe scripts/hirschberg_e2_source_control.py --output research/hirschberg_localization/runs/e2_added25_cap10_seed42_v1
```

Run mới phải chưa tồn tại. `protocol.json` lưu chuỗi mẫu dự kiến/hash/exposure trước optimizer update đầu tiên. `completion.json` chỉ xuất hiện sau khi hoàn tất và kiểm tra toàn vẹn. Checkpoint có optimizer, sampler/queue và torch RNG state.
