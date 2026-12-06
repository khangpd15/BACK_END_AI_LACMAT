# Paired resolution fine-tune pilot v1

Chốt trước optimizer update: hai nhánh input192/control và input256, cùng initial state từ checkpoint giữ lại eye_crop_192_v1/best.pt (cc1e9558be005b809b0d5ee79644a56bfe6d8342d251e748d32230b6530d9941). Đây là pilot fine-tune, không phải seed replication hoặc 40-epoch from-scratch experiment.

134 train / 268 mắt, 23 validation theo frozen snapshot sampling_replication_seeds7_2026_v1. normal_115 tiếp tục excluded; 12 người fullface mới giữ reference_eval_only, không train hoặc dùng lựa chọn checkpoint; historical test không đọc thành tensor.

CPU4 threads deterministic, Adam lr=0.0001, batch8, seed31415, 280 updates mỗi nhánh (~8.36 lượt mỗi mắt). Hai nhánh dùng đúng cùng indices từ BatchStream268; sampling uniform. Không vector loss mới, sampling cap, augmentation, architecture hay crop algorithm mới. Network tiny_unet_eye_v3, half-crop/canonical flip, letterbox và argmax decode gốc.

Resolution target sigma: 2.5*(size/192), để Gaussian có cùng độ rộng tương đối trên input; không giữ sigma2.5 gây đổi blur khi tăng grid. Loss spatial Gaussian CE +0.1 visibility CE, unchanged formula. Target generation kiểm tra khớp function gốc khi size192. Giá trị source-to-grid vẫn dùng rounded actual sx/sy của prepare().

Primary endpoint final step280, không chọn best validation; save70/140/210/280 nhưng chỉ report final. So sánh paired final256-vs-final192 trên cùng29 scale-valid measurable validation eyes và cả42 measurable eyes/raw pixels; center88 visible, visibility coverage, lỗi theo người/nguồn, bootstrap resample23 validation people. Baseline retained192 report riêng; lịch sử backbone/backend/optimizer policy không là đối chứng from-scratch matched.

Validation đã được xem nhiều lần. Không promotion từ pilot một seed; nếu cải thiện cần replication/phương án validation thêm. Không evaluate12 reference để chọn độ phân giải. Không train classifier hoặc override checkpoint. Protocol, source, data/scale snapshot, protected file hashes được lưu trước train. Chỉ xuất artifacts vào run mới. Không cài package hoặc thử GPU.
