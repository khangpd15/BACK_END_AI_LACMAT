# Cấu trúc hiện tại — 22/11/2026

```text
HIRSCHBERG_METHOD/
├── app/
│   ├── models/                 # Model service hiện có
│   ├── schemas/                # Schema
│   ├── services/               # Suy luận
│   └── workspace_paths.py      # Đọc đường dẫn lịch sử, không cần junction
├── cv/                         # Quality gate
├── data/
│   ├── raw/                    # Dataset nguồn
│   ├── curated/                # Bộ ảnh tuyển chọn
│   ├── incoming/               # Ảnh mới, chưa tự đủ điều kiện train
│   ├── reviews/                # Bộ review và lịch sử nhãn
│   ├── processed/              # Crop, features và annotation trung gian
│   └── splits/hirschberg_602020_v1/
│       ├── all.jsonl
│       ├── train.jsonl         # 94 ảnh
│       ├── val.jsonl           # 31 ảnh
│       ├── test.jsonl          # 31 ảnh
│       └── summary.json        # Hash, nguồn nhãn và thống kê
├── research/
│   ├── hirschberg_localization/ # Mã và run trước đây
│   └── hirschberg_training/     # Pipeline train chung 60/20/20 và runs/
├── scripts/                    # Lệnh sử dụng, gồm maintenance/
├── tests/                      # Kiểm thử
├── artifacts/screening_uploads/ # Ảnh upload và kết quả từng ca
├── reports/                    # Báo cáo và kết quả đánh giá
├── docs/                       # Tài liệu
├── audits/                     # Hồ sơ kiểm tra
└── archive/
    ├── provenance/ai/          # Ledger và README của cấu trúc ai cũ
    ├── source_snapshots/       # Mã trước khi đổi đường dẫn và snapshot cũ
    ├── reference_copies/       # Bản tham chiếu còn giữ
    └── packages/               # Vị trí gói lưu trữ
```

Không còn junction tương thích ở thư mục gốc. Khi đọc manifest/snapshot cũ, mã hoạt động dùng `resolve_workspace_path()` để chuyển sang vị trí chính. Không viết lại ảnh, nhãn và snapshot lịch sử chỉ để đổi đường dẫn. Runner trong run/snapshot cũ giữ nguyên mã lịch sử; dùng điểm vào hoạt động tại `scripts/`.

Tỷ lệ 60/20/20 dùng chung cho localizer và classifier: 156 ảnh được chia 94/31/31. Test không dùng chọn checkpoint. Không đưa ảnh trong `incoming/` hoặc upload vào train chỉ vì tên thư mục.

Run mới giữ checkpoint, config, manifest hash, source snapshot, lịch sử loss, metrics và biểu đồ cùng nhau. Model mới không tự thay bundle service/web.

`.venv312` là môi trường chính. `.venv` và `venv` còn giữ vì chưa xác minh có thể bỏ; VS Code ẩn môi trường và thư mục tạm. Các vị trí `data/labels` và `data/normalized` có sẵn vẫn được giữ.

Hồ sơ thay đổi: `audits/layout_v2_602020_20261122/`. Mã trước khi sửa: `archive/source_snapshots/layout_before_v2_20261122/`. Audit cũ mô tả trạng thái tại thời điểm cũ; junction đã được loại có chủ đích theo `aliases_removed.json`.
