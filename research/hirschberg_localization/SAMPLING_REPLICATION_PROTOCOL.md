# Đối chứng lặp E0/E2, chốt trước khi train

Hai seed mới cố định: **7 và 2026**. Seed 42 đã quan sát chỉ được báo riêng như kết quả khám phá, không tính là một lần xác nhận độc lập. Không thêm seed theo kết quả thuận lợi.

Mỗi seed có hai nhánh cùng initial weights: uniform (E0 +25) và cap10 (E2). Initial weights được khởi tạo mới theo seed, không fine-tune checkpoint đã xem validation. Sampler dùng cùng seed trong cặp, giữ prefix thứ tự bên trong từng nguồn. Sampling cap10 dùng 896 lượt mắt nguồn mới / 8.960 lượt; uniform khoảng 18,7%. Cả 268 mắt được dùng.

Giữ nguyên network tiny_unet_eye_v3, crop/coordinate/decoder, loss spatial CE + 0.1 visibility CE, Adam lr=0.001, batch=8, CPU 4 threads deterministic. Không augmentation/loss vector mới. 134 ảnh train, 23 ảnh validation từ nguồn cũ, snapshot/scale đóng băng. Không dùng test hoặc nhãn bệnh chưa biết của 25 ảnh bổ sung; không train classifier.

Mỗi nhánh 1.120 optimizer updates. Lưu 280/560/840/1120; primary là 1120, không chọn best validation. Bốn nhánh interleave; network không có dropout/BatchNorm hay random augmentation. Resume chỉ tại milestone chung đã lưu đầy đủ cho cả bốn nhánh, replay stream trước khi tiếp tục. Không ghi đè checkpoint/annotation/model cũ.

Phân tích: báo E2-E0 từng seed trên cùng 42 mắt paired và 29 mắt có iris scale; mean và sample SD giữa hai seed xác nhận. Khoảng bootstrap subject cho hai model cố định từng seed chỉ mô tả validation sampling. Hai seed chưa đủ khẳng định tỷ lệ tối ưu hay statistical significance. Báo riêng theo nguồn, zero vector sai, visibility, train-only nguồn mới; không loại outlier. Giữ model eye_crop_192_v1, không tự promotion.

```powershell
.\.venv312\Scripts\python.exe scripts/hirschberg_sampling_replication.py --output research/hirschberg_localization/runs/sampling_replication_seeds7_2026_v1
```

Validation đã được xem nhiều lần. Nguồn mới chỉ có trong train; không tuyên bố generalization cho nguồn mới hoặc độ chính xác lâm sàng. Dữ liệu/annotation/model gốc và các run E0/E1/E2 được hash bảo vệ trước và sau run.
