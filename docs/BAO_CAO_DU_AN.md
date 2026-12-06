# BÁO CÁO KHẢO SÁT DỰ ÁN `HIRSCHBERG_METHOD`

Ngày khảo sát: 2026-12-03  
Phạm vi: Chỉ đọc (không chỉnh sửa code, không train lại, không cài thêm gói).

---

## PHẦN 1: Cấu trúc dự án

### 1.1. Cây thư mục (tối đa 4 cấp, bỏ qua `.git`, `__pycache__`, `node_modules`, `venv`/`.venv`/`.venv312`)

```text
HIRSCHBERG_METHOD/
├── .vscode/
│   └── settings.json
├── app/
│   ├── models/
│   │   ├── research/               # 7 file .joblib (classifier nghiên cứu v0.1..v0.6)
│   │   ├── best_model.onnx         # Model ONNX bilateral ResNet-18 (42.883 MB)
│   │   └── best_model.pt           # Trọng số PyTorch tương ứng (42.966 MB)
│   ├── schemas/                    # Pydantic schemas (screening.py, research_measurement.py)
│   ├── services/                   # Service suy luận (ONNX, Hirschberg AI, geometry, QC)
│   │   └── cv/                     # quality_gate.py
│   ├── config.py
│   └── workspace_paths.py          # Ánh xạ đường dẫn lịch sử
├── archive/                        # Bản lưu lịch sử, provenance, snapshot code cũ
│   ├── packages/
│   ├── provenance/ai/hirschberg/models/
│   ├── reference_copies/hirschberg/
│   └── source_snapshots/           # hirschberg/, layout_before_v2_20261122/
├── artifacts/
│   └── screening_uploads/          # ~100+ thư mục ca upload (UUID) và kết quả review
├── audits/                         # Hồ sơ kiểm toán dữ liệu, nhãn, layout
│   ├── cleanup_20261005/
│   ├── clear_image_filter_initial_20261010/
│   ├── cnn_geometry_phase1_20261005/
│   ├── gaze_cleanup_20261005/
│   ├── label_geometry_20261009_v1/
│   ├── layout_v2_602020_20261122/
│   └── obsolete_cleanup_20261122/
├── cv/
│   └── quality_gate.py             # Kiểm tra chất lượng ảnh đầu vào
├── data/
│   ├── curated/clear_images_20261010_strict/   # Ảnh tuyển chọn (eso, exo, nor)
│   ├── labels/                     # labels.csv
│   ├── normalized/                 # Trống (0 item)
│   ├── processed/                  # 28 file CSV/JSONL + cropped_img_localization_train_v1/
│   ├── raw/                        # dataset_by_pedseye_manifest/, harschberg_data_detect/, manifests/
│   ├── reviews/                    # folder_localizer_autosave_v1/, hirschberg_review_all_v1/, real_landmark_review_20261011_v1/
│   └── splits/hirschberg_602020_v1/ # Chia 60/20/20: train.jsonl (94), val.jsonl (31), test.jsonl (31)
├── docs/                           # Tài liệu kỹ thuật, schema, kế hoạch
│   ├── backend/
│   ├── research/
│   ├── HIRSCHBERG_AUDIT_RETRAIN_V1.md
│   ├── WORKSPACE_STRUCTURE.md
│   └── BAO_CAO_DU_AN.md            # Báo cáo này
├── integrations/
│   └── backend_resnet50_20261122/  # Gói tích hợp backend gồm app/hirschberg_runtime/models/
├── reports/                        # ~50+ thư mục/file báo cáo, log, confusion matrix, overlays
├── research/
│   ├── hirschberg_localization/    # Code & runs/ cho localizer (pupil, reflex, iris, eyelid)
│   ├── hirschberg_phase4/          # Thử nghiệm phase 4
│   └── hirschberg_training/        # Pipeline 60/20/20 & runs/ (shared, resnet18, resnet50, folder_localizer)
├── scripts/                        # ~100+ script train, infer, audit, review, convert
│   └── maintenance/                # Script dọn dẹp, kiểm tra layout
└── tests/                          # Unit/integration tests (pytest)
    └── research/
```

### 1.2. Chức năng từng thư mục chính
- `app/`: Mã nguồn runtime/API (`services/`, `schemas/`) và model phục vụ suy luận (`best_model.onnx`, `best_model.pt`, `models/research/*.joblib`).
- `cv/`: Module kiểm tra chất lượng ảnh (`quality_gate.py`).
- `data/`: Toàn bộ dữ liệu ảnh nguồn (`raw/`, `curated/`), dữ liệu trung gian (`processed/`), nhãn review của người dùng (`reviews/`), và tập chia chuẩn 60/20/20 (`splits/hirschberg_602020_v1/`).
- `research/`: Mã nguồn và thư mục `runs/` lưu checkpoint, `config.json`, `metrics.json`, `summary.json` của các mô hình localizer và classifier.
- `scripts/`: Tập hợp script huấn luyện, suy luận, đánh giá, kiểm toán dữ liệu, và các công cụ gán nhãn thủ công.
- `integrations/`: Gói xuất khẩu runtime (`backend_resnet50_20261122`) chứa các bundle model đã đóng gói.
- `reports/` & `audits/`: Kết quả benchmark, ma trận nhầm lẫn, overlay kiểm tra trực quan, và hồ sơ kiểm toán chống rò rỉ dữ liệu.
- `archive/`: Bản sao lưu cấu trúc và mã nguồn cũ trước khi chuẩn hóa layout ngày 22/11/2026.

### 1.3. Thống kê ảnh và file nhãn trong các thư mục dữ liệu

#### A. Trong `HIRSCHBERG_METHOD/data/`
- `data/curated/clear_images_20261010_strict/`:
  - `eso/`: **44 ảnh**, 0 file nhãn tại chỗ.
  - `exo/`: **19 ảnh**, 0 file nhãn tại chỗ.
  - `nor/`: **59 ảnh**, 0 file nhãn tại chỗ.
  - Thư mục gốc có 1 ảnh + 6 file JSON (`manifest.json`, `excluded_images.json`, v.v.).
- `data/raw/dataset_by_pedseye_manifest/`:
  - `esotropia_patient_before/`: **20 ảnh**, 0 file nhãn.
  - `exotropia_patient_before/`: **14 ảnh**, 0 file nhãn.
  - `normal_patient_minifest_after/`: **33 ảnh**, 0 file nhãn.
- `data/raw/harschberg_data_detect/`:
  - `esotropia_harschberg/`: **55 ảnh**, `exotropia_harschberg/`: **40 ảnh**, `normal_harschberg/`: **41 ảnh**, `debug/`: **20 ảnh**, `rejected/`: **366 ảnh** (tổng 522 ảnh; có 1 file `report.csv` ở gốc).
- `data/reviews/hirschberg_review_all_v1/`:
  - `eso/`: **211 ảnh**, `exo/`: **203 ảnh**, `normal/`: **204 ảnh** (tổng **618 ảnh**).
  - File nhãn tập trung ở thư mục cha (`reviews.jsonl`, `reviews.latest.json`, v.v. — tổng 23 file metadata/nhãn). Theo `audits/label_geometry_20261009_v1/REPORT.md`, trong 618 ảnh có **163 ảnh đã review** và **455 ảnh chưa review**.
- `data/processed/cropped_img_localization_train_v1/`: **25 ảnh**, 2 file (`preparation.json`, `reviews.jsonl`).
- `data/reviews/real_landmark_review_20261011_v1/`: **5 thư mục con**, mỗi thư mục có 1 ảnh + 1 `result.json`.
- `data/splits/hirschberg_602020_v1/summary.json`: Chia 156 ảnh từ `hirschberg_localization_split_verified_v1.jsonl` thành **train: 94**, **val: 31**, **test: 31**. Lưu ý nhãn **iris 4 điểm** chỉ có trên **11–12 ảnh** (train), **4–5 ảnh** (val), **6 ảnh** (test), còn phần lớn các ảnh còn lại mới có nhãn `pupil` và `reflex` (89–92 ảnh train).

#### B. Trong `D:\IMAGE_REAL_STRABISMUS\finetune_detact_iris` (dữ liệu gán nhãn detect iris mới)
- `train_detact_iris_img/detact_byHAND_iris/`: **200 ảnh** (`.jpg`).
  - `labels/`: **78 file `.txt`** chuẩn YOLO (`train_detact_iris_eyelid_001.txt` đến `078.txt`).
  - **122 ảnh chưa có nhãn `.txt`**: từ `train_detact_iris_eyelid_079.jpg` đến `train_detact_iris_eyelid_200.jpg`.
- `train_detact_iris_img/detact_byMODEL_iris/`: **1.125 ảnh**, **0 file nhãn**.
- `valid_detact_iris_img/`: **160 ảnh**, **0 file nhãn**.
- `test_detact_iris_img/`: **160 ảnh**, **0 file nhãn**.

---

## PHẦN 2: Các model hiện có

Tổng cộng tìm thấy **260 file model** (`.pt`, `.onnx`) trong toàn bộ dự án (chưa tính 7 file `.joblib` trong `app/models/research/`), phần lớn là các checkpoint theo seed/trial trong `research/` và bản sao đóng gói trong `integrations/` và `archive/`. Không tìm thấy file `.pth`, `.engine`, `.tflite`, `.h5`, `.keras`, `.safetensors`, `.pkl`, `.ckpt` nào, và **không có `args.yaml` của Ultralytics YOLO** (chỉ có `results.csv` của `folder_localizer`).

### 2.1. Bảng tổng hợp các model chính (loại bỏ các bản sao trùng lặp theo seed/archive)

| Đường dẫn | Kích thước (MB) | Ngày sửa đổi | Kiến trúc / Framework | Bài toán | Danh sách lớp (`names`) | `imgsz` | Dữ liệu train | Chỉ số đạt được (từ `metrics.json` / `summary.json`) |
|---|---:|---|---|---|---|---|---|---|
| `app/models/best_model.onnx` & `app/models/best_model.pt` | 42.883 / 42.966 | 2026-10-02 | ResNet-18 (`remicare-bilateral-resnet18-v1`, PyTorch/ONNX) | Classify (2 lớp, screening lác) | 2 lớp (`logits` shape `[batch, 2]`, threshold 0.20) | `224x224` (Bilateral Eye ROI) | không tìm thấy | không tìm thấy |
| `app/models/research/hirschberg_candidate_v0.6_ensemble_v2.joblib` (+ 6 file `.joblib` v0.1..v0.6) | không tìm thấy (ngoài nhóm `.pt`) | — | scikit-learn / LightGBM + EfficientNet-B0 (`timm`) + ONNX features | Classify (3 lớp: normal/eso/exo) | `normal`, `esotropia`, `exotropia` | feature vector | Manifest Hirschberg nghiên cứu | Xem `reports/hirschberg_candidate_v0.6_ensemble_v2_eval.json` |
| `research/hirschberg_training/runs/shared_602020_20261122_v1/localizer_best.pt` | 0.483 | 2026-11-22 | `tiny_unet_twelve_targets_v1` (PyTorch) | Regression tọa độ 12 điểm (pupil, reflex, 4 điểm iris × 2 mắt) | 12 targets (`od/os_pupil`, `reflex`, `iris_left/right/top/bottom`) | `192` | `data/splits/hirschberg_602020_v1` (94 train / 31 val / 31 test) | mAP: không áp dụng. Epoch tốt nhất: 52. Train `od_pupil` mean: 7.07 px, `od_iris_left` mean: 7.19 px (11 mẫu) |
| `research/hirschberg_training/runs/shared_602020_20261122_v1/classifier_best.pt` | 0.441 | 2026-11-22 | `image_geometry_cnn_v1` (PyTorch) | Classify (3 lớp) | `normal`, `esotropia`, `exotropia` | `192` | `hirschberg_602020_v1` (94/31/31) | Epoch 20. Train acc: 79.79%, Val acc: 67.74%, Test acc: **64.52%** (macro-F1: 0.650) |
| `research/hirschberg_training/runs/resnet50_602020_20261122_v1/classifier_best.pt` | 90.515 | 2026-11-22 | `resnet50_image_geometry_v1` (random init, PyTorch) | Classify (3 lớp) | `normal`, `esotropia`, `exotropia` | `192` | `hirschberg_602020_v1` (94/31/31) | Epoch 25. Train acc: 69.15%, Val acc: 70.97%, Test acc: **70.97%** (macro-F1: 0.703) |
| `research/hirschberg_training/runs/resnet50_hpo_validation_20261122_v1/classifier_best.pt` (+ `ablation_v2`, `regularization_v1`) | 90.505 | 2026-11-22 | `resnet50_imagenet_finetune_geometry_v1` (ImageNet pretrained + geometry, PyTorch) | Classify (3 lớp) | `normal`, `esotropia`, `exotropia` | `192` | `hirschberg_602020_v1` (94/31/31) | Epoch 19. Train acc: 100%, Val acc: **90.32%** (macro-F1: 0.905). Test trên 122 ảnh `clear_images`: **76.23%** (có trùng SHA với train) |
| `research/hirschberg_training/runs/folder_localizer_20261122_v1/localizer_best.pt` | ~0.48 | 2026-11-22 | `tiny_unet_twelve_targets_v1` (PyTorch) | Regression tọa độ 12 điểm | 12 targets (pupil, reflex, 4 điểm iris) | `192` | Folder 48 ảnh train | Epoch 22/42. Train `od_pupil` mean: 21.72 px (median 12.96 px), `od_reflex` mean: 24.28 px |
| `research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1/iris_four_final.pt` | 1.413 | 2026-10-11 | `iris_four_extrema_groupnorm_v1` (`IrisFour`, PyTorch) | Regression tọa độ 4 điểm biên iris | `iris_left`, `iris_right`, `iris_top`, `iris_bottom` | `192` | 83 mắt (121 ảnh nguồn) — **TRAIN ONLY** | 600 steps, SmoothL1. `iris_left` mean error (TRAIN): 1.57 px |
| `research/hirschberg_localization/runs/localizers_balanced_20261030_v1/iris_four_final.pt` | ~1.41–4.10 | 2026-10-30 | `iris_four_extrema_groupnorm_v1` (PyTorch) | Regression tọa độ 4 điểm biên iris | 4 điểm biên iris | `192` | 83 mắt — **TRAIN ONLY** | 600 steps. Center error mean (TRAIN): **1.92 px** (median 1.44 px) |
| `research/hirschberg_localization/runs/cv_visibility_prior_20261030_v1/all_old_direct_v1/iris_pupil/iris_four_final.pt` | 4.104 | 2026-10-30 | `iris_four_extrema_groupnorm_v1` (PyTorch) | Regression tọa độ 4 điểm biên iris | 4 điểm biên iris | `192` | 83 mắt — **TRAIN ONLY** | 600 steps. Center error mean (TRAIN): **1.54 px** (median 1.17 px) |
| `research/hirschberg_localization/runs/cv_visibility_prior_20261030_v1/iris_eyelid_200ep_20261031_v1/iris_final.pt` & `iris_refined200.pt` | — | 2026-10-31 | Branch iris (200 epochs, PyTorch) | Regression tọa độ 4 điểm biên iris | 4 điểm biên iris | — | 83 mắt — **TRAIN ONLY** | 200 epochs. Before center mean: 1.54 px; After: 1.59 px |
| `research/hirschberg_localization/runs/eyelid_reviewed_20261011_v1/candidate_final.pt` & `.../iris_eyelid_200ep_20261031_v1/eyelid_final.pt` | 0.467 | 2026-10-11 / 2026-10-31 | `eyelid_small_unet_v1` (`small_UNet_GroupNorm`, PyTorch) | Segment mask mi mắt | Mask vùng mở mắt / mi mắt | `192` | 69 mắt (35 ảnh) — **TRAIN FIT ONLY** | 600 steps / 200 epochs. TRAIN Dice: **0.9697**, TRAIN IoU: **0.9414** (chưa có val/test độc lập) |
| `research/hirschberg_localization/runs/eye_crop_192_v1/best.pt` | 0.474 | — | `tiny_unet_eye_v3` (PyTorch) | Regression / localizer trên eye crop | không tìm thấy chi tiết | `192` | 109 train / 23 val | Epoch 34/40 |
| `integrations/backend_resnet50_20261122/app/hirschberg_runtime/models/learned_eye_roi_eso_exo_v1/eye_roi.pt` | 34.014 | 2026-11-22 | Detector/ROI crop 2 mắt (PyTorch) | Detect vùng 2 mắt (eye ROI) | Eye ROI | không tìm thấy | không tìm thấy | Epoch 45 |
| `integrations/backend_resnet50_20261122/app/hirschberg_runtime/models/resnet50_joint48_20261122_v1/classifier.pt` & `joint_localizer.pt` | 90.49 / 0.47 | 2026-11-22 | `resnet50_imagenet_finetune_geometry_v1` + `tiny_unet_twelve_targets_v1` | Classify + Localize 12 điểm | 3 lớp + 12 targets | `192` | 48 ảnh / split | Epoch 19 (classifier) / Epoch 52 (localizer) |

### 2.2. Đánh giá riêng cho IRIS và MI MẮT / GÓC MẮT
- **Model bắt IRIS**:
  - **Đã có** các model **hồi quy tọa độ 4 điểm biên iris** (`iris_left`, `iris_right`, `iris_top`, `iris_bottom`) thuộc họ `IrisFour` (`iris_four_final.pt`, `iris_refined200.pt`) và localizer chung 12 điểm (`tiny_unet_twelve_targets_v1` trong `localizer_best.pt`). Các model này hoạt động trên **eye crop 192×192** sau khi đã cắt vùng mắt.
  - **CHƯA có** model **object detection (bounding box YOLO)** chuyên bắt iris trực tiếp từ ảnh strip 2 mắt như bộ `D:\IMAGE_REAL_STRABISMUS\finetune_detact_iris` mà bạn đang chuẩn bị.
- **Model MI MẮT / GÓC MẮT**:
  - **Đã có** model **segmentation mi mắt** (`eyelid_small_unet_v1`: `eyelid_final.pt`, `eyelid_reviewed_20261011_v1/candidate_final.pt`, `matched_bundle_20261101_v1/eyelid.pt`), nhưng mới chỉ báo cáo **TRAIN FIT ONLY** trên 69 mắt / 35 ảnh (Dice 0.9697 trên chính tập train).
  - **Chưa có** model detect/landmark **góc mắt (inner/outer canthi)** tự huấn luyện riêng; trong pipeline nghiên cứu (`docs/HIRSCHBERG_AUDIT_RETRAIN_V1.md`), dự án đang dựa vào **MediaPipe FaceMesh** để lấy đường bao mí trên ảnh đủ khuôn mặt.

---

## PHẦN 3: Model tên `IrisCoordNet`

- Kết quả tìm kiếm toàn bộ mã nguồn (`.py`, `.md`, `.json`, `.txt`, `.yaml`, `.yml`, `.html`) bằng `Select-String` và Python script: **0 kết quả (`IrisCoordNet` không tồn tại ở bất kỳ file nào trong dự án `HIRSCHBERG_METHOD`)**.
- **Không có mã nguồn, không có file trọng số, và không có lời gọi nào** tới `IrisCoordNet` trong pipeline.
- *Ghi chú thực tế*: Kiến trúc hồi quy tọa độ iris hiện có trong dự án tên là **`IrisFour`** (trong `research/hirschberg_localization/iris_four_points.py`), có nối thêm lưới tọa độ `(xx, yy)` chuẩn hóa `[-1, 1]` vào kênh ảnh đầu vào (dạng CoordConv) trước 3 block encoder `e1, e2, e3` và đầu `head` xuất 8 giá trị cho 4 điểm biên iris (`iris_left`, `iris_right`, `iris_top`, `iris_bottom`).

---

## PHẦN 4: Công nghệ và môi trường

### 4.1. Ngôn ngữ & Framework (kiểm tra từ `requirements.txt` và `.\.venv312\Scripts\python.exe -m pip list`)
- **Python**: 3.12 (`.venv312` là môi trường chính theo `docs/WORKSPACE_STRUCTURE.md`).
- **Deep Learning & Inference**: `torch==2.7.1+cu128`, `torchvision`, `timm`, `onnxruntime==1.30.0`, `mediapipe==0.10.14`.
- **Xử lý ảnh & Dữ liệu**: `opencv-python==4.14.0.94`, `opencv-contrib-python==5.0.0.93`, `pillow==12.3.0`, `numpy==2.5.3`, `pandas==3.0.6`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `matplotlib==3.11.2`.
- **Web / Backend / Test**: `fastapi==0.142.2`, `uvicorn==0.54.0`, `pydantic==2.13.5`, `pytest==9.1.1`.
- **Lưu ý quan trọng**: Không thấy `ultralytics` (YOLO) hay `tensorflow` được cài trong `.venv312` hay liệt kê trong `requirements.txt`.

### 4.2. Công cụ gán nhãn đang có trong dự án
1. `scripts/hirschberg_manual_annotator.py`: Giao diện OpenCV GUI, click 4 điểm (`od_pupil`, `od_reflex`, `os_pupil`, `os_reflex`), xuất CSV (`data/processed/hirschberg_manual_annotations.csv`).
2. `scripts/hirschberg_iris_scale_tool.py` & `scripts/hirschberg_review_tool.py`: Giao diện Tkinter, gán nhãn/review điểm biên ngang iris và visibility, lưu JSONL.
3. `scripts/serve_localizer_review.py` + `research/hirschberg_training/localizer_review.html`: Giao diện Web HTML + HTTP server có autosave, review tọa độ và trạng thái `visible` / `occluded` / `not_visible`, lưu JSON.
4. `scripts/iris_hand_annotator.py` + `scripts/iris_hand_annotator.html` (mới tạo): Giao diện Web vẽ Bounding Box cho `detact_byHAND_iris`, lưu trực tiếp chuẩn YOLO `.txt` (`labels/`) + `annotations.json`.

### 4.3. Phần cứng (từ `nvidia-smi`)
- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU
- **VRAM**: 6141 MiB (~6 GB)
- **Driver / CUDA**: Driver `610.78`, CUDA UMD `13.3` (PyTorch đang dùng `cu128`).

### 4.4. Các script chính
- **Chuẩn bị & chia dữ liệu**: `scripts/prepare_hirschberg_602020.py`, `scripts/split_hirschberg_reviews.py`, `scripts/research_dataset_pipeline.py`.
- **Huấn luyện Localizer (Iris / Pupil / Reflex / Eyelid)**: `scripts/train_folder_localizer.py`, `scripts/train_iris_four_points_reviewed.py`, `scripts/train_eyelid_reviewed.py`, `scripts/train_pupil_center_direct.py`, `scripts/train_learned_eye_roi.py`.
- **Huấn luyện Classifier (lác 3 lớp)**: `scripts/train_hirschberg_602020.py`, `scripts/train_hirschberg_resnet18.py`, `scripts/train_hirschberg_resnet50.py`, `scripts/run_resnet50_ablation.py`, `scripts/tune_hirschberg_resnet50.py`.
- **Suy luận & Đánh giá / Kiểm toán**: `scripts/infer_hirschberg.py`, `scripts/test_resnet50_folder.py`, `scripts/test_cnn_geometry_folder.py`, `scripts/validate_hirschberg_pipeline.py`, `scripts/audit_hirschberg_labels.py`.

---

## PHẦN 5: Đánh giá và đề xuất

### 5.1. Model nào dùng được ngay, model nào nên bỏ hoặc train lại
- **Dùng được làm baseline ngay**:
  - `app/models/best_model.onnx` (`StrabismusInferenceService` trong `app/services/strabismus_inference_service.py`): Chạy được trên `224x224` Bilateral Eye ROI với QC gate sẵn.
  - `research/hirschberg_training/runs/resnet50_hpo_validation_20261122_v1/classifier_best.pt` + `shared_602020_20261122_v1/localizer_best.pt`: Là bộ pipeline mới nhất (22/11/2026) theo chuẩn chia 60/20/20, đạt Val acc 90.32% trên 31 ảnh val.
- **Nên cẩn trọng / train lại (chỉ là bản pilot trên TRAIN)**:
  - `iris_four_final.pt`, `eyelid_final.pt` (`eyelid_reviewed_20261011_v1`), `folder_localizer_finetune_20261122_v1` (có `od_pupil` mean error lên tới 85.65 px, p95 568.65 px do overfitting/mất ổn định ở epoch 1/15).

### 5.2. Các vấn đề dữ liệu phát hiện từ tài liệu kiểm toán
1. **Trùng lặp ảnh & rò rỉ dữ liệu đánh giá** (`reports/image_real_strabismus_resnet50_20261122_v1/REPORT.md`): Trong 141 ảnh kiểm tra chỉ có 134 SHA duy nhất (7 bản trùng), và **141/141 ảnh đều có bản trùng SHA trong dữ liệu phát triển**. Chưa có mã bệnh nhân (patient ID) để kiểm định tách theo người.
2. **Thiếu nhãn iris cực độ trong tập chia chuẩn** (`data/splits/hirschberg_602020_v1/summary.json`): Trong 94 ảnh train, chỉ có **11–12 ảnh** có nhãn `iris_left/right/top/bottom`, quá ít so với 90–92 ảnh có nhãn `pupil/reflex`.
3. **Bộ `finetune_detact_iris` đang gán nhãn dở dang**: `detact_byHAND_iris` mới gán nhãn **78/200 ảnh**, còn `detact_byMODEL_iris` (1.125 ảnh), `valid_detact_iris_img` (160 ảnh), `test_detact_iris_img` (160 ảnh) đều **chưa có nhãn**.
4. **Giới hạn của ảnh eye-crop khi dùng MediaPipe** (`docs/HIRSCHBERG_AUDIT_RETRAIN_V1.md`): Ảnh crop chỉ có 2 mắt thường không đủ khuôn mặt để chạy MediaPipe FaceMesh và ước lượng pose (22 ảnh bị loại ở bước `prepared_pose_coordinates_fixed`).

### 5.3. Những thứ còn thiếu để đạt mục tiêu dự án
1. **Model Object Detection (YOLO/RT-DETR)** cho **iris** và **mi mắt** trực tiếp trên ảnh strip 2 mắt (hiện chưa cài `ultralytics` và chưa có model bbox).
2. **Tập Test độc lập theo bệnh nhân (patient-level)** chưa từng tiếp xúc trong quá trình phát triển/train localizer hay classifier.
3. **Bước đo reflex ổn định**: Hiện tại đo reflex trong `hirschberg_dual_branch_pipeline.py` dùng ngưỡng cường độ cứng `>230` (dễ fail khi nhiều glint hoặc ánh sáng yếu) và phụ thuộc độ chính xác của pupil/iris center.

### 5.4. 3 việc nên làm tiếp theo (theo thứ tự ưu tiên)
1. **Hoàn tất gán nhãn tay 122 ảnh còn lại** (`079`–`200`) trong `detact_byHAND_iris` bằng `scripts/iris_hand_annotator.py`, và gán tay tối thiểu cho `valid_detact_iris_img` (160 ảnh) + `test_detact_iris_img` (160 ảnh) để có tập val/test độc lập thực sự.
2. **Cài `ultralytics` (sau khi được phép) và train model YOLOv8n/YOLO11n detect Iris** trên 200 ảnh đã gán tay, sau đó dùng model này auto-label/hỗ trợ kiểm duyệt lại 1.125 ảnh trong `detact_byMODEL_iris` trước khi gộp train.
3. **Mở rộng nhãn mi mắt (eyelid) và bổ sung patient ID**: Tách rõ tập train/val/test theo từng bệnh nhân (không trùng SHA/người), rồi đánh giá lại toàn bộ pipeline đo độ lệch Hirschberg (iris + mi mắt + reflex) trên tập test sạch.

---

## Những điều chưa chắc chắn & File không đọc được
- **Những điều chưa chắc chắn**:
  - Tập nhãn gốc của `app/models/best_model.onnx` (`best_model.pt`) không có `config.json` hay `metrics.json` đi kèm trong `app/models/`, nên không xác định được số lượng ảnh train và độ chính xác gốc của riêng file này.
  - Chưa kiểm tra mã bệnh nhân (patient identity) của 200 ảnh trong `detact_byHAND_iris` và `valid/test_detact_iris_img` nên chưa rõ có ảnh cùng một người bị chia sang cả train và val/test hay không.
  - Không thể kết luận hiệu năng tổng hóa (generalization) của `eyelid_final.pt` và `iris_four_final.pt` vì các file `summary.json`/`metrics.json` của chúng đều ghi rõ chỉ đo trên `TRAIN ONLY` / `TRAIN FIT ONLY`.
- **Những file không đọc được / không kiểm tra chi tiết**:
  - Chưa mở kiểm tra từng file trọng số bên trong thư mục lưu trữ `archive/` (chỉ thống kê sự tồn tại).
  - Các file binary `.joblib` (7 file trong `app/models/research/`) không được load/unpickle trực tiếp để tránh rủi ro thực thi mã không an toàn; thông tin về chúng được đọc từ tên file và code gọi trong `app/services/hirschberg_ai_service.py`.
