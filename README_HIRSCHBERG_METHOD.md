# Hirschberg — Huấn luyện và thử nghiệm AI

Dự án định vị **pupil / reflex / iris** và phân loại **normal / esotropia / exotropia** từ ảnh hai mắt. Các mô hình và kết quả phục vụ nghiên cứu, cần người review.

## Cấu trúc chính

```text
app/         Service suy luận, schema, model hiện hành và ánh xạ đường dẫn
cv/          Kiểm tra chất lượng ảnh
data/        Dữ liệu nguồn, review, dữ liệu trung gian và split
research/    Mã mô hình, huấn luyện và kết quả từng run
scripts/     Lệnh chuẩn bị dữ liệu, train, evaluate và review
tests/       Kiểm thử tự động
artifacts/   Ảnh upload và kết quả từng ca
reports/     Báo cáo đánh giá
docs/        Hướng dẫn kỹ thuật
audits/      Hồ sơ kiểm tra và thay đổi
archive/     Snapshot, tài liệu cũ và provenance
```

Đã bỏ các junction ở thư mục gốc và chuyển `ai/` vào `archive/provenance/ai/`. Các chương trình hoạt động dùng vị trí chính; đường dẫn trong manifest lịch sử được ánh xạ lúc đọc bởi `app/workspace_paths.py`. Không sao chép dataset khi chia tập.

## Dữ liệu và tỷ lệ 60/20/20

Split mới: `data/splits/hirschberg_602020_v1/`.

| Tập | Ảnh | Normal | Esotropia | Exotropia |
|---|---:|---:|---:|---:|
| Train | 94 | 37 | 29 | 28 |
| Validation | 31 | 12 | 10 | 9 |
| Test | 31 | 13 | 9 | 9 |

Tỷ lệ thực tế: 60,26% / 19,87% / 19,87% do làm tròn trên 156 ảnh. Giữ người và ảnh cùng SHA-256 trong một tập. Nguồn là bộ review có mã người đã xác nhận; dùng review mới cho pupil/reflex khi hợp lệ. Iris chỉ dùng bốn điểm đã review trong snapshot tham chiếu. Thiếu nhãn được mask, không tự điền.

Các ảnh đã được dùng trong phát triển trước đây. Split này dành cho model khởi tạo mới; không phải cohort kiểm định lâm sàng độc lập. Đọc `summary.json` để xem số điểm có nhãn từng tập.

## Huấn luyện

Dùng Python 3.12 trong `.venv312`, chạy từ thư mục gốc:

```powershell
.\.venv312\Scripts\python.exe -B scripts/train_hirschberg_602020.py
```

Mặc định dùng CUDA, tối đa 60 epoch cho localizer chung 12 điểm và 80 epoch cho classifier ảnh + geometry. Có dừng sớm; chọn checkpoint bằng validation. Geometry đến từ localizer mới, không lấy tọa độ nhãn làm đầu vào classifier. Khởi tạo ngẫu nhiên, không nạp model cũ từng tiếp xúc ảnh test.

Kết quả: `research/hirschberg_training/runs/shared_602020_20261122_v1/`, gồm hai checkpoint, `bundle.json`, config, lịch sử train, metrics, dự đoán và biểu đồ. Run v1 đã thực hiện; lần tiếp theo phải truyền `--output` với tên mới để không ghi đè. Dùng `--device cpu` khi cần.

Tạo split mới ở thư mục khác:

```powershell
.\.venv312\Scripts\python.exe -B scripts/prepare_hirschberg_602020.py --output data/splits/hirschberg_602020_v2
```

Không đổi split hoặc chọn siêu tham số dựa trên kết quả test. Tăng cường ảnh chỉ áp dụng TRAIN.

### Thử ResNet-18

```powershell
.\.venv312\Scripts\python.exe -B scripts/train_hirschberg_resnet18.py --output research/hirschberg_training/runs/resnet18_602020_v2
```

Run `resnet18_602020_20261122_v1` đã hoàn tất: giữ localizer và split, thay backbone ảnh bằng ResNet-18 khởi tạo mới. TEST 21/31 (67,74%) so với CNN 20/31 (64,52%); đây là so sánh thăm dò trên tập nhỏ, chưa thay runtime. Xem [báo cáo ResNet-18](research/hirschberg_training/runs/resnet18_602020_20261122_v1/REPORT.md).

Thử ResNet-50 với cùng điều kiện:

```powershell
.\.venv312\Scripts\python.exe -B scripts/train_hirschberg_resnet50.py --output research/hirschberg_training/runs/resnet50_602020_v2
```

Run `resnet50_602020_20261122_v1` đã hoàn tất: TEST 22/31 (70,97%), macro-F1 0,7028. Accuracy cao hơn một ảnh so ResNet-18, nhưng nhận đúng esotropia/exotropia ít hơn; balanced accuracy và NLL không tốt hơn ResNet-18. Chưa thay model đang dùng. Xem [báo cáo ResNet-50](research/hirschberg_training/runs/resnet50_602020_20261122_v1/REPORT.md).

### Tìm siêu tham số ResNet-18 pretrained

```powershell
.\.venv312\Scripts\python.exe -B scripts/tune_hirschberg_resnet18.py --output research/hirschberg_training/runs/resnet18_hpo_v2
.\.venv312\Scripts\python.exe -B scripts/summarize_resnet18_hpo.py --run research/hirschberg_training/runs/resnet18_hpo_v2
```

Run `resnet18_hpo_602020_20261122_v1` đã hoàn tất 27 cấu hình sàng lọc và sáu lượt xác nhận seed, dùng ImageNet pretrained với AdamW, LR backbone/head riêng và ReduceLROnPlateau. Chọn cấu hình theo mean validation NLL ba seed; không dùng TEST để chọn lại. TEST ba seed: 20/31, 21/31, 21/31; trung bình66,67%, chưa cải thiện rõ so baseline. Chỉ giữ ba checkpoint cấu hình thắng, không thay runtime. Xem [báo cáo tuning ResNet-18](research/hirschberg_training/runs/resnet18_hpo_602020_20261122_v1/REPORT.md).

### ResNet-50 pretrained: validation-only HPO

```powershell
.\.venv312\Scripts\python.exe -B scripts/tune_hirschberg_resnet50.py --output research/hirschberg_training/runs/resnet50_hpo_validation_v2
.\.venv312\Scripts\python.exe -B scripts/report_resnet50_hpo.py --run research/hirschberg_training/runs/resnet50_hpo_validation_v2
```

Run `resnet50_hpo_validation_20261122_v1` hoàn tất33 lượt, kiểm tra frozen/trainable BN, không đánh giá lại TEST. Validation mean3: accuracy86,02% ±7,45 điểm phần trăm, NLL0,4831 ±0,0982. Đây là validation dùng lựa chọn, chưa phải cải thiện trên cohort độc lập. Chưa thay runtime. [Báo cáo đầy đủ](research/hirschberg_training/runs/resnet50_hpo_validation_20261122_v1/experiment_report.md) gồm lệnh đánh giá cohort mới; [manifest mẫu](docs/resnet50_independent_cohort_example.json) cần điền dữ liệu đã xác minh.

### Đối chứng tăng regularization ResNet-50

```powershell
.\.venv312\Scripts\python.exe -B scripts/tune_resnet50_regularization.py --output research/hirschberg_training/runs/resnet50_regularization_v2
.\.venv312\Scripts\python.exe -B scripts/report_resnet50_regularization.py --run research/hirschberg_training/runs/resnet50_regularization_v2
```

Run `resnet50_regularization_20261122_v1` hoàn tất31 lượt mới: 23 screening (baseline,10 thay một yếu tố,12 kết hợp), sau đó baseline và top3 ứng viên chạy đủ ba seed. Baseline tái hiện chính xác và vẫn có NLL validation trung bình thấp nhất. Dropout0,5 hoặc WD0,03 giảm SD giữa seed nhưng không cải thiện mean NLL. Chưa dùng TEST hoặc thay runtime. [Báo cáo đối chứng](research/hirschberg_training/runs/resnet50_regularization_20261122_v1/experiment_report.md).

### Ablation nhánh ảnh và geometry

```powershell
.\.venv312\Scripts\python.exe -B scripts/run_resnet50_ablation.py --output research/hirschberg_training/runs/resnet50_ablation_v3
.\.venv312\Scripts\python.exe -B scripts/report_resnet50_ablation.py --run research/hirschberg_training/runs/resnet50_ablation_v3
```

Thiết kế cố định 5 arm × 3 seed: full fusion, image-only, geometry-only, fusion bỏ iris và fusion chỉ giữ tọa độ. Giữ localizer, split và hyperparameter; chọn checkpoint theo Validation NLL, không chạy TEST. Shared initialization, thứ tự batch và brightness augmentation được đối chiếu theo seed. `ablation_results.csv` chứa metrics/parameter counts từng lượt; các checkpoint riêng được giữ trong `trials/`. Script từ chối ghi đè run đã có.

Run `resnet50_ablation_20261122_v2` đã hoàn tất 15 lượt. Full fusion A0 vẫn có mean Validation NLL tốt nhất: 0,4831, accuracy 86,02%; image-only 0,6300 / 74,19%; geometry-only 0,8255 / 63,44%; bỏ iris 0,5765 / 78,49%; chỉ giữ tọa độ 0,5212 / 80,65%. Geometry bổ sung tín hiệu trong giao thức này; chưa có bằng chứng nên bỏ iris hoặc nhóm confidence/validity. Validation chỉ 31 người đã dùng phát triển, chưa phải kiểm định độc lập. 19 tests đạt, 15 checkpoint strict reload, 491 hash bảo vệ giữ nguyên. [Báo cáo ablation](research/hirschberg_training/runs/resnet50_ablation_20261122_v2/experiment_report.md) · [CSV](research/hirschberg_training/runs/resnet50_ablation_20261122_v2/ablation_results.csv).

### Cải thiện localizer và bổ sung nhãn TRAIN

```powershell
.\.venv312\Scripts\python.exe -B scripts/improve_hirschberg_localizer.py --output research/hirschberg_training/runs/localizer_improvement_v2
.\.venv312\Scripts\python.exe -B scripts/report_localizer_improvement.py --run research/hirschberg_training/runs/localizer_improvement_v2
```

Run `localizer_improvement_20261122_v1` hoàn tất 9 localizer fits +9 classifier fits. Đã bổ sung124 tọa độ iris ngang từ nhãn human review cũ, chỉ TRAIN;14 xung đột được giữ nguyên để review. Candidate L2 giảm mean iris error trên cùng Validation từ12,16 xuống9,67 px, nhưng chưa cải thiện mean classifier NLL: pipeline cũ0,4831, mới raw48 0,4839, mới gating0,5611. Giữ pipeline hiện tại; không TEST/deploy. Nhãn iris visibility/top-bottom mới vẫn cần người review, không tự suy từ proposals. [Báo cáo](research/hirschberg_training/runs/localizer_improvement_20261122_v1/experiment_report.md) · [Review94 ảnh TRAIN](research/hirschberg_training/runs/localizer_improvement_20261122_v1/human_review/index.html).

Sau khi người review xuất JSON, lưu file trong workspace rồi dùng `--human-reviews <path_to_json>` với output mới. Import chỉ chấp nhận target được xác nhận rõ, đúng SHA/người và tọa độ nguồn; không sửa split cũ hoặc đưa VAL/TEST vào TRAIN. `candidate_localizer_best.pt` là candidate mới, còn bundle nghiên cứu chọn pipeline theo mean Validation NLL; cả hai không tự được áp dụng vào runtime.

### Kiểm tra thư mục ảnh thực tế

```powershell
.\.venv312\Scripts\python.exe -B scripts/test_resnet50_folder.py --source D:/IMAGE_REAL_STRABISMUS --output reports/image_real_strabismus_resnet50_v2 --owner-confirmed-capture --owner-confirmed-labels
```

Chỉ truyền hai cờ khi đã xác nhận ảnh không lật/nhìn nguồn sáng và nhãn eso/exo/nor có tham chiếu chuyên môn. Script chỉ đọc nguồn và ghi kết quả trong workspace; unknow không phải lớp normal. Lượt `image_real_strabismus_resnet50_20261122_v1` đã xử lý141 ảnh, 122 ảnh có nhãn: 93/122 khớp (76,23%), bỏ trùng86/115 (74,78%). Toàn bộ141 ảnh có bản trùng dữ liệu phát triển nên đây là recheck, không phải TEST mới độc lập. [Báo cáo](reports/image_real_strabismus_resnet50_20261122_v1/REPORT.md) · [Gallery](reports/image_real_strabismus_resnet50_20261122_v1/index.html).

Đối chiếu cùng thư mục bằng CNN + Geometry baseline:

```powershell
.\.venv312\Scripts\python.exe -B scripts/test_cnn_geometry_folder.py --source D:/IMAGE_REAL_STRABISMUS --output reports/image_real_strabismus_cnn_geometry_v2 --owner-confirmed-capture --owner-confirmed-labels
```

Lượt `image_real_strabismus_cnn_geometry_20261122_v1` xử lý đủ 141 ảnh, đúng 51/122 ảnh có nhãn (41,80%); bỏ trùng 47/115 (40,87%). Cùng ảnh/localizer với ResNet-50; không train hoặc thay production. [Báo cáo và so sánh](reports/image_real_strabismus_cnn_geometry_20261122_v1/REPORT.md) · [Gallery CNN](reports/image_real_strabismus_cnn_geometry_20261122_v1/index.html) · [Dự đoán hai mô hình](reports/image_real_strabismus_cnn_geometry_20261122_v1/comparison.csv).

## Công cụ hiện có

```powershell
.\.venv312\Scripts\python.exe -B scripts/hirschberg_review_tool.py --check
.\.venv312\Scripts\python.exe -B scripts/hirschberg_real_screening_page.py --port 8774
.\.venv312\Scripts\python.exe -B -m pytest -q
```

Web/service vẫn dùng bundle đã cấu hình trước đó. Model vừa train được giữ làm ứng viên riêng, không tự thay model đang chạy. Một số thí nghiệm cũ đã được dọn checkpoint; tra `RETIRED.md` trước khi chạy lại.

## Tài liệu

- [Bản đồ thư mục](docs/WORKSPACE_STRUCTURE.md).
- [Hồ sơ cấu trúc mới và split](audits/layout_v2_602020_20261122/).
- [Đợt dọn file cũ](audits/obsolete_cleanup_20261122/REPORT.md).
- README trước khi đổi: `archive/source_snapshots/layout_before_v2_20261122/README.md`.

VS Code ẩn môi trường Python và thư mục tạm để cây dự án gọn hơn; các môi trường vẫn còn trên đĩa. Interpreter chính là `.venv312`.
