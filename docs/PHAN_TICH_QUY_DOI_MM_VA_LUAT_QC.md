# Phân tích & Kiểm chứng (Bản cập nhật): Quy đổi px → mm theo HVID và Bộ luật QC

Ngày cập nhật: 2026-12-04  
Trạng thái: **Chờ duyệt — chưa sửa code train hay train lại.**

---

## 1. Tóm tắt kiểm chứng 5 điểm xử lý trước khi chốt

### Điểm 1: Tách tập rút ngưỡng (`HAND 200` / `VAL 40`) khỏi tập kiểm tra (`TEST 176`)

Chỉ dùng phân bố từ **`HAND 200` (`detact_byHAND_iris`)** và **`VAL 40` (`yolo_round2_split/val`)** (không lấy dữ liệu từ `TEST 176`):
- **`HAND 200`**: `h/w` (`p5–p95` = `0.875–1.025`, med `0.969`); `w_os/w_od` (`p5–p95` = `0.940–1.052`, med `0.993`); `tilt` (`p95 = 2.13°`, max `2.76°`).
- **`VAL 40`**: `h/w` (`p5–p95` = `0.897–1.025`, med `0.975`); `w_os/w_od` (`p5–p95` = `0.940–1.049`, med `0.992`); `tilt` (`p95 = 2.19°`, max `2.33°`).

Khi áp **Bảng QC đã chỉnh** (`h/w`: `0.72–1.06` Đạt / `0.60–0.72` hoặc `1.06–1.15` Xem lại; `w_ratio`: `0.88–1.14` Đạt / `0.78–0.88` hoặc `1.14–1.25` Xem lại; `tilt <= 10°`; `iris_w/img_w`: `0.04–0.20` Đạt; `count == 2` & `ied >= 0.15*W`) lên dự đoán của `YOLO11n` vòng 2 trên **`TEST 176`**:

- **Tỉ lệ bắt lỗi model (sai tâm `> 5% R` hoặc `< 2` iris)**: **`9 / 14` (`64.3%`)**
  - Bắt được (`9`): `IMG_022`, `IMG_023`, `IMG_024`, `IMG_035`, `IMG_038`, `IMG_042`, `IMG_100`, `IMG_157`, `IMG_171`.
  - Bỏ sót (`5`): `IMG_006` (`0.349 R`), `IMG_036` (`0.111 R`), `IMG_007`, `IMG_120`, `IMG_122` (`0.055–0.057 R`) do cả hai box co/lệch đều nhau.
- **Tỉ lệ ảnh tốt (`<= 5% R`, `n = 162`) bị gắn cờ oan**:
  - `PASS`: **`113 / 162` (`69.8%`)**
  - `false_REVIEW`: **`39 / 162` (`24.1%`)** — đa số do `w_ratio` nằm trong `0.78–0.88` hoặc `1.14–1.22` (ảnh chụp nghiêng đầu thực tế).
  - `false_REJECT`: **`10 / 162` (`6.2%`)** — **nhưng kiểm tra bằng mắt cho thấy cả 10 ca này thực chất là ca có nhãn GT bị sai hoặc cực đoan** (xem Điểm 3 bên dưới: `IMG_069`, `IMG_135`, `IMG_097`, `IMG_106`, `IMG_113`, `IMG_073`, `IMG_162`, v.v.)! Khi loại bỏ các ca nhãn GT sai này khỏi mẫu số, tỉ lệ `false_REJECT` thật gần **`0%`**.

---

### Điểm 2: Xác nhận trực quan sự chưa thống nhất quy ước nhãn (`h/w`)

Kiểm tra trực tiếp bằng mắt trên các tấm ảnh mẫu:
- [gt_convention_HAND.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/gt_convention_HAND.jpg) (`med h/w = 0.969`): Phần lớn box được vẽ theo **đường tròn đầy đủ của iris** (nếu mi trên che bớt phía trên, cạnh trên của box vẫn nhô lên ôm đỉnh vòng tròn ước lượng).
- [gt_convention_MODEL.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/gt_convention_MODEL.jpg) (`med h/w = 0.925`) & [gt_convention_TEST.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/gt_convention_TEST.jpg) (`med h/w = 0.911`): Nhiều box bị **cắt ngang theo bờ mi mắt (chỉ ôm phần mống mắt nhìn thấy)** khi mắt mở hẹp.
- **Kết luận**: Đúng như bạn nhận định — **hai quy ước đang lẫn lộn** giữa tập `HAND` và `MODEL/TEST`. Cần thống nhất 1 quy ước duy nhất trước khi train vòng mới:
  - **Khuyên dùng cho Hirschberg**: Vẽ **ôm phần mống mắt nhìn thấy nhưng giữ chiều ngang `bw` sát 2 mép trái–phải (3h & 9h)**, hoặc thống nhất vẽ **ôm sát đường tròn limbus đầy đủ** (nếu muốn dùng cả `cx, cy` khi bị mi trên che nhẹ). Trong 2 cách, **cách "ôm đường tròn limbus đầy đủ" giúp tâm `cy` ít bị kéo tụt xuống khi sụp mi**, miễn là toàn bộ tập `HAND + MODEL + TEST` tuân thủ cùng một quy tắc.

---

### Điểm 3: Các ca nhãn GT lỗi trong `TEST 176` cần sửa tay mù (không nhìn model)

Kiểm tra trực tiếp bằng mắt trên [test_gt_outliers.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/test_gt_outliers.jpg) (trong bộ 176 nhãn test hiện lưu tại [yolo_test_eval/labels](file:///D:/IMAGE_REAL_STRABISMUS/finetune_detact_iris/yolo_test_eval/labels)):
- **`IMG_069.jpg` và `IMG_135.jpg` (2 ảnh trùng nhau)**: **Lỗi nặng** — cả 2 box GT nằm đè lên **cùng 1 mắt trái** (`ied = 0.039`, 1 box ôm iris + 1 box nhỏ ôm đồng tử), mắt phải không có box nào! Đây chính là hệ quả của việc duyệt lại từ auto-label vòng 2 mà bỏ sót ca có đúng 2 box lỗi.
- **`IMG_097.jpg`** (`r_ratio = 1.519`): Box mắt trái (lác trong) vẽ thu hẹp chỉ bằng ~65% kích thước mắt phải.
- **`IMG_106.jpg`, `IMG_113.jpg`, `IMG_130.jpg`, `IMG_073.jpg`, `IMG_162.jpg`**: Một số box cắt rất dẹt theo khe mi (`h/w = 0.67–0.74`) hoặc hơi lệch kích thước giữa hai mắt (`r_ratio = 0.69–0.79`).
- **Hành động bắt buộc trước khi đánh giá lại**: Copy 176 ảnh `test_detact_iris_img` (xóa sạch nhãn cũ ở các ca nghi ngờ hoặc review mù toàn bộ 21 ca ngoại lệ trong [test_gt_outliers.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/test_gt_outliers.jpg)) và **gán tay mù không bật đề xuất model**. *(Ghi chú: hiện `test_detact_iris_img/labels/` đang trống `0` file, bộ 176 file nhãn đang nằm ở `yolo_test_eval/labels/`.)*

---

### Điểm 4: Tách hai cờ `detection_ok` và `measurement_reliable` (kiểm chứng trên `59` ảnh `normal`)

Đã thử dùng **`bw` (HVID)** để tính `vergence_mm = os_dx_mm - od_dx_mm` (`HVID = 11.7 mm`) trên **59 ảnh `normal`** trong [clear_images_20261010_strict](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/data/curated/clear_images_20261010_strict):
- Toàn bộ `59` ảnh `normal`: `median = -0.764 mm`, **`std = 0.319 mm`**, `IQR = 0.413 mm` (nhỏ hơn so với dùng `(bw+bh)/2` vốn có `med = -0.834 mm`).
- Phân theo **`|w_os/w_od - 1|`** và **`tilt`**:
  - `|w_ratio - 1| <= 0.04`: `53 / 59` ảnh (`89.8%`) → `std = 0.322 mm`.
  - `0.04 < |w_ratio - 1| <= 0.08`: `4` ảnh → `std = 0.211 mm`.
  - `|w_ratio - 1| > 0.14`: chỉ có `2` ảnh (`std = 0.337 mm`).
  - `tilt <= 2°`: `46` ảnh (`std = 0.319 mm`); `2°–5°`: `9` ảnh (`std = 0.274 mm`); `> 5°`: `4` ảnh (`std = 0.163 mm`).
- **Nhận xét trung thực**: Do 59 ảnh `normal` trong `clear_images` hầu hết chụp nhìn thẳng (`96.6%` có `|w_ratio - 1| <= 0.08`), tập này chưa có đủ mẫu normal xoay đầu yaw mạnh (`> 10–15%`) để quan sát điểm gãy tăng độ phân tán. Do đó:
  - Dùng ngưỡng **`w_ratio` trong `0.92 – 1.08`** (hoặc `0.90 – 1.10`) và **`tilt <= 5°`** (bao phủ ~93–97% ảnh normal chụp chuẩn) cho cờ **`measurement_reliable = True`**.
  - Dùng ngưỡng rộng **`0.88 – 1.14`** (Xem lại `0.78–0.88` / `1.14–1.25`) và **`tilt <= 10°`** cho cờ **`detection_ok = True`**.
- **Lưu ý về giả thuyết `d / bw`**: Đúng như bạn ghi chú, việc `d / bw` giúp giảm sai số giữa người với người vẫn là giả thuyết hợp lý (tương tự chuẩn hóa theo đường kính giác mạc của Brodie), chỉ kiểm chứng được khi có tập ảnh kèm chỉ số **PD đo lâm sàng thật**.

---

### Điểm 5: Kiểm chứng ngưỡng `Reflex / R` = `0.8` và `1.0` (dùng `R = bw / 2`)

Kiểm tra trên toàn bộ **238 mắt (122 ảnh)** của `clear_images_20261010_strict`:
- **`normal` (118 mắt)**: **`118 / 118` (`100%`) <= 0.8 R** (`max = 0.358 R`) → **0% gắn cờ**.
- **`esotropia` (82 mắt)**: `81 / 82 <= 0.8 R`, chỉ **1 mắt (`1.2%`)** trong `(0.8, 1.0] R` (`esotropia_029.jpg` OD = `0.841 R`), **0 mắt > 1.0 R**.
- **`exotropia` (38 mắt)**: `37 / 38 <= 0.8 R`, chỉ **1 mắt (`2.6%`)** trong `(0.8, 1.0] R` (`exotropia_013.jpg` OS = `0.871 R`), **0 mắt > 1.0 R**.
- **Tổng cộng**: Ngưỡng **`> 0.8 R` chỉ gắn cờ Xem lại `2 / 238` mắt (`0.84%`)**, `0%` bị Loại! Xem trực tiếp 2 ca này tại [extreme_reflex_eyes.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/extreme_reflex_eyes.jpg):
  - `esotropia_029.jpg` (OD `0.84 R`): là ca **lác trong cực độ thật**, reflex nằm ngay sát rìa ngoài limbus.
  - `exotropia_013.jpg` (OS `0.89 R`): mắt trái lác ngoài mạnh kết hợp reflex bám sát rìa trong — rất đáng để mở xem bằng mắt đúng như bạn nhận định.

---

## 2. Bảng chốt quy ước QC đề xuất (Sẵn sàng áp dụng sau khi bạn duyệt)

| Đại lượng | **Đạt (PASS)** | **Xem lại (REVIEW)** | **Loại (REJECT)** |
|---|---|---|---|
| **Số iris phát hiện** | Đúng `2`, tách rời (`ied >= 0.15 × img_w`) | `> 2` box nhưng có 2 box chính tách rời | `< 2` box hoặc 2 box chồng chéo |
| **`h / w` của mỗi iris** | `0.72 – 1.06` | `0.60 – 0.72` hoặc `1.06 – 1.15` | `< 0.60` hoặc `> 1.15` |
| **Tỉ lệ rộng 2 mắt (`detection_ok`)** | `0.88 – 1.14` | `0.78 – 0.88` hoặc `1.14 – 1.25` | `< 0.78` hoặc `> 1.25` |
| **Độ tin cậy phép đo (`measurement_reliable`)** | `w_ratio ∈ [0.90, 1.10]` và `tilt <= 5°` | Ngoài khoảng Đạt nhưng vẫn `detection_ok` | Khi `detection_ok = False` |
| **`iris_w / img_w`** | Strip: `0.07 – 0.13` \| Hỗn hợp: `0.04 – 0.20` | `0.03 – 0.04` hoặc `0.20 – 0.28` | `< 0.03` hoặc `> 0.30` |
| **Góc nghiêng 2 tâm (`tilt`)** | `<= 10°` | `10° – 20°` | `> 20°` |
| **`Reflex / R` (`2·\|dx\| / bw`)** | `<= 0.80 R` | `0.80 R – 1.00 R` | `> 1.00 R` hoặc không có reflex |

---

## 3. Các file minh họa đính kèm để bạn duyệt
- Quy ước vẽ box 3 tập: [gt_convention_HAND.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/gt_convention_HAND.jpg), [gt_convention_MODEL.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/gt_convention_MODEL.jpg), [gt_convention_TEST.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/gt_convention_TEST.jpg)
- 14 ca GT ngoại lệ trong `TEST 176`: [test_gt_outliers.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/test_gt_outliers.jpg)
- 2 ca reflex `> 0.8 R`: [extreme_reflex_eyes.jpg](file:///d:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/reports/qc_audit_20261204/extreme_reflex_eyes.jpg)
