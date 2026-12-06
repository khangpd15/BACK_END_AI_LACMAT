# GIỚI THIỆU NGHIÊN CỨU
## Đánh giá dấu hiệu lệch trục mắt bằng phản xạ giác mạc Hirschberg và rà soát pipeline AI hiện tại

**Loại tài liệu:** giới thiệu phương pháp, mô tả hệ thống và phân tích thử nghiệm nội bộ  
**Phạm vi:** workspace HIRSCHBERG_METHOD, các artifact đang có tại ngày 15/10/2026  
**Đối tượng đọc:** nhóm nghiên cứu, kỹ sư phần mềm và người rà soát lâm sàng

> **Cập nhật triển khai 15/10/2026 sau rà soát:** đã bổ sung input contract, bỏ fallback chia đôi ảnh/nhân đôi một mắt ở service, bảo toàn hướng ảnh đã xác nhận ở web, thống nhất đầu ra có lớp thành `HUMAN_REVIEW`, thêm bộ đo localizer và thí nghiệm thay pupil/reflex bằng tọa độ review. Bộ clear được dùng làm ground truth nhãn lớp theo xác nhận của chủ dự án; audit hiện có 115 ảnh duy nhất, trong đó 112 đã tiếp xúc huấn luyện. Chi tiết ở [PIPELINE_VALIDATION.md](PIPELINE_VALIDATION.md) và [báo cáo chạy mới](../../../reports/pipeline_validation_20261015_v2/REPORT.md). Các mô tả fallback crop và kết quả CLI `PREDICTED` bên dưới là ghi nhận phiên bản trước cải tiến, không phải hành vi runtime mới.

> **Giới hạn sử dụng.** Tài liệu giải thích nguyên lý và ghi nhận một thử nghiệm phần mềm trên ảnh nghiên cứu. Nội dung không thay thế khám mắt. Đầu ra của các model trong workspace được khai báo là nghiên cứu, chưa phải chẩn đoán, chưa được xác nhận như thiết bị y tế. Khi cần kết luận lệch trục, đo độ lệch hoặc quyết định điều trị, cần bác sĩ/orthoptist khám trực tiếp bằng quy trình phù hợp.

## Tóm tắt

Phép thử Hirschberg quan sát vị trí phản xạ ánh sáng trên giác mạc khi người được khám nhìn vào một nguồn sáng đặt gần đường nhìn của người khám. Dấu hiệu cần đọc ở **từng mắt** là vị trí phản xạ giác mạc so với tâm đồng tử; dấu hiệu khi **so sánh hai mắt** là độ đối xứng của hai phản xạ trong cùng điều kiện fixation. Khi mắt lệch vào trong, phản xạ ở mắt lệch thường nằm về phía thái dương so với tâm đồng tử; khi mắt lệch ra ngoài, phản xạ thường nằm phía mũi. Đọc này đòi hỏi biết hướng ảnh và tình trạng fixation. Phản xạ hơi lệch nasal có thể gặp ở người không lác do góc kappa/khác biệt giữa trục đồng tử và trục nhìn.

Hirschberg là phép quan sát sàng lọc/ước lượng. Hướng dẫn AAO ghi cover test chính xác hơn corneal light reflex test; cover-uncover nhận diện tropia, còn alternate prism cover test được dùng để đo tổng độ lệch khi hợp tác cho phép.[1][2] Một ảnh đơn lẻ không ghi lại chuyển động khi che mắt và không chứng minh được người đó thật sự fixation vào đâu.

Workspace đang lưu **nhiều pipeline**, không phải một model duy nhất. Service CLI cấu hình bundle `hirschberg-candidate-v0.6-ensemble-v2`, nhưng lần chạy ví dụ trong tài liệu đã fallback sang `hirschberg-candidate-v0.5-safe` vì thiếu dependency EfficientNet. Trong khi đó, trang web thử nghiệm là một engine PyTorch khác, với các bộ định vị pupil/reflex/iris, kiểm tra chất lượng và classifier ba lớp. Hai luồng không thể coi là cùng một model hay cùng một kết quả.

Ba ảnh train đã review được chạy qua CLI hiện hành để minh họa hành vi: một ảnh nhãn thư mục esotropia dự đoán esotropia, một ảnh nhãn exotropia cũng dự đoán esotropia, và một ảnh normal bị abstain thành `INCONCLUSIVE`. Đây là ví dụ mô tả, không phải đánh giá hiệu năng độc lập. Báo cáo benchmark nội bộ v0.6 v2 ghi coverage 77,2% trên 136 ảnh nhưng tập này có 109 ảnh train và 27 ảnh validation; không thấy một test độc lập trong báo cáo. Vì vậy các chỉ số đó không chứng minh hiệu năng khái quát lâm sàng.

## 1. Mục tiêu và câu hỏi nghiên cứu

Tài liệu tập trung vào bốn câu hỏi:

1. Đọc hướng lệch trục mắt như thế nào từ phản xạ giác mạc theo nguyên lý Hirschberg?
2. Đánh giá mỗi mắt riêng ra sao, rồi so sánh hai mắt thế nào mà không nhầm hướng ảnh với bên mắt giải phẫu?
3. Phần mềm hiện đo những gì, model nào tạo ra từng phần, và phân loại cuối được tạo bằng cách nào?
4. Dữ liệu và kiến trúc hiện tại hỗ trợ được kết luận gì; còn thiếu bằng chứng nào trước khi diễn giải như một phép đo lâm sàng?

Đây là rà soát kỹ thuật và phương pháp, không phải nghiên cứu xác nhận chẩn đoán. Các thuật ngữ “esotropia”, “exotropia” và “normal” trong dữ liệu được dùng theo nhãn nguồn/review của từng bộ dữ liệu. Chúng không mặc nhiên là kết luận lâm sàng đã được đối chiếu hồ sơ khám độc lập.

## 2. Nguyên lý đọc dấu hiệu Hirschberg

### 2.1. Phản xạ nào cần quan sát?

Nguồn sáng tạo một điểm phản xạ nhỏ trên giác mạc. Người được khám được hướng nhìn thẳng vào nguồn sáng. Người khám xác định đồng tử và phản xạ giác mạc **trên cùng một mắt**, sau đó so vị trí giữa hai mắt. Khi fixation ổn định và hình học phù hợp, hai phản xạ tương đối cân xứng là dấu hiệu hỗ trợ hai mắt đang hướng gần cùng một mục tiêu.

Điểm phản xạ không phải là tâm đồng tử, tâm mống mắt hay điểm sáng võng mạc. Trong dữ liệu review của dự án, các trường `pupil` và `reflex` là hai điểm riêng. Vector từ pupil đến reflex mô tả hướng phản xạ trên ảnh. Phần mềm cần biết phản xạ đang tìm có đúng là **primary corneal reflex** của nguồn sáng hay không; một chấm sáng khác trên kính/giác mạc có thể làm sai vector.

### 2.2. Hướng ngang và dọc

Khi xét **mắt bị lệch** dưới fixation thẳng:

| Dấu hiệu trên mắt đang xét | Diễn giải định hướng thường dùng |
|---|---|
| Reflex lệch về thái dương so với tâm đồng tử | Gợi ý mắt lệch vào trong (esotropia); mắt quay vào trong làm ảnh phản xạ tương đối chuyển ra phía thái dương |
| Reflex lệch về phía mũi so với tâm đồng tử | Gợi ý mắt lệch ra ngoài (exotropia) |
| Reflex lệch lên trên | Có thể gợi ý hypotropia của mắt đang xét theo quy ước mô tả của AAO; cần đối chiếu với hướng nhìn và mắt còn lại |
| Reflex lệch xuống dưới | Có thể gợi ý hypertropia của mắt đang xét; cần khám vận nhãn và đánh giá chuyên môn |

Bảng này nói về **vị trí reflex tương đối với pupil trên mắt đang xét**, không nói rằng hướng chuyển động của mắt và hướng dịch chuyển phản xạ giống nhau. Dịch chuyển reflex ngang thường được mô tả ngược hướng quay của mắt lệch. Hướng dọc và torsion khó định lượng từ một ảnh thông thường; không nên phân loại chúng bằng ngưỡng pixel chưa kiểm định.

Sơ đồ sau minh họa cho **mắt phải người được khám (OD)** khi người khám đứng đối diện: mũi ở phía phải hình. Khi xét mắt trái, phía nasal/temporal trong hệ tọa độ ảnh đổi bên. Nếu ảnh selfie bị lật gương mà không biết lịch sử lật, không thể gán chắc phải/trái giải phẫu chỉ bằng vị trí trên khung hình.

![Sơ đồ nguyên lý đọc phản xạ giác mạc ở mắt phải](figures/hirschberg_direction_schematic.png)

**Hình 1.** Sơ đồ quy ước, không phải dữ liệu bệnh nhân và không biểu diễn một ảnh đo thật. Reflex hơi nasal có thể là biến thể sinh lý; bất đối xứng rõ mới làm tăng nghi ngờ, nhưng cần xét fixation và các yếu tố giải phẫu.

### 2.3. Hướng nhìn, fixation và góc kappa

Kết quả phụ thuộc người được khám có nhìn vào đúng nguồn sáng hay không. Nếu mắt nhìn lệch khỏi nguồn sáng, phản xạ thay đổi dù không có lệch trục tương ứng. Ảnh chụp tĩnh không chứng minh được fixation đã được duy trì; điều kiện ánh sáng, vị trí camera/đèn, khoảng cách, đầu nghiêng, góc mặt, kính và chất lượng ảnh cũng có thể làm lệch hoặc che phản xạ.

Góc kappa là góc giữa trục nhìn và trục đồng tử giải phẫu. Khi fovea nằm temporal so với trục đồng tử, reflex có thể trông lệch nasal và mô phỏng exotropia; một số sai khác giải phẫu có thể tạo ấn tượng ngược lại. Reflex thường hơi nasal ở mắt orthophoric, do đó không nên xem mọi lệch vài pixel là bệnh.[3]

Độ lệch pixel không tự chuyển thành prism dioptre hay độ góc. Cần thước đo/calibration phù hợp, biết kích thước và hình học mắt, định nghĩa điểm và điều kiện chụp; các quan hệ kinh nghiệm có biến thiên giữa người. Mã nguồn `geometry.py` của dự án chủ động ghi `physical_mm=None` và `clinical_angle_degrees=None`, phù hợp với việc chưa tuyên bố chuyển đổi lâm sàng.

## 3. Quy trình đánh giá từng mắt và so sánh hai mắt

Phần này mô tả cách tổ chức quan sát cho người được đào tạo trong môi trường khám/nghiên cứu đã được phê duyệt. Nó không phải hướng dẫn tự chẩn đoán từ ảnh điện thoại.

### Bước 1 — Chuẩn hóa điều kiện quan sát

- Người được khám nhìn vào một mục tiêu fixation có thể nhìn rõ; nguồn sáng đặt gần đường nhìn của người khám/camera. Giữ khoảng cách, hướng đầu và điều kiện chiếu sáng nhất quán trong cùng lượt đo.
- Ghi mục tiêu fixation, khoảng cách gần/xa, kính đang đeo, tư thế đầu, nguồn sáng/camera và ảnh có mirror/rotation hay không.
- Xác nhận hai mắt mở, đồng tử và reflex quan sát được. Nếu một bên chớp, bị che, phản xạ lẫn nhiều nguồn sáng hoặc chất lượng không đủ, ghi “không đánh giá được” thay vì gán hướng.
- Đánh giá sensory/fixation theo quy trình chuyên môn trước thao tác dissociation khi phù hợp; AAO lưu ý trình tự kiểm tra có thể ảnh hưởng kết quả.[1]

### Bước 2 — Đọc mắt phải và mắt trái riêng

Với mỗi mắt, đánh dấu (hoặc xác nhận bằng người review) tâm đồng tử `P=(x_p,y_p)` và primary corneal reflex `R=(x_r,y_r)`. Vector ảnh thô:

```text
dx = x_r - x_p
dy = y_r - y_p
r  = bán kính mống mắt đã review, nếu có
```

Đọc dấu ngang chỉ sau khi biết hướng ảnh và ánh xạ giải phẫu. Trong quy ước dự án, `OD` là mắt phải, `OS` là mắt trái; `image_left` và `image_right` là bên ảnh. Với ảnh không gương, `image_left` thường tương ứng OD khi nhìn chính diện, còn ảnh gương đảo ánh xạ. Nhưng quy ước này phải được xác nhận từ capture metadata; không suy ra từ tên file.

Đặt mỗi mắt vào một trong các trạng thái tối thiểu: reflex gần tâm; lệch nasal; lệch temporal; lệch dọc; reflex không rõ; pupil không rõ; fixation không chắc. Hướng đơn lẻ là dấu hiệu sàng lọc. Đừng biến vị trí pixel thành độ lệch prism nếu chưa có calibration và validation phù hợp.

### Bước 3 — So sánh hai mắt trong cùng khung ảnh

So sánh vị trí reflex ở hai mắt tương đối với pupil, không so tọa độ pixel tuyệt đối giữa hai vùng crop khác kích thước. Trình tự gợi ý:

1. Đặt hai mắt trong cùng hệ tọa độ ảnh và cùng trạng thái mirror/rotation.
2. Đọc vector pupil → reflex từng mắt.
3. Chuẩn hóa theo kích thước mống mắt chỉ khi scale đã được review và phép đo đường kính đáng tin.
4. Xem hai vector có tương xứng về hướng/độ lớn hay không; xem có bất đối xứng ngang/dọc.
5. Đối chiếu với fixation và cover-uncover: khi che mắt đang fixation, quan sát mắt còn lại có chuyển động bắt fixation không.
6. Nếu cần định lượng độ lệch, sử dụng phương pháp cover/prism phù hợp bởi người có chuyên môn.

Một cặp phản xạ đối xứng không loại trừ phoria, lác gián đoạn, góc nhỏ hoặc bất thường chỉ xuất hiện ở hướng nhìn khác. Một cặp bất đối xứng cũng chưa đủ để gọi tên mắt lác nếu chưa xác định bên fixation, mirror, angle kappa, bất thường mống mắt/giác mạc và chất lượng landmark. AAO mô tả cover-uncover là cách nhận diện tropia, cover test chính xác hơn corneal light reflex, còn alternate cover test kết hợp prism được dùng để đo tổng độ lệch.[1][2]

### Bước 4 — Xác nhận mắt nào lệch

Quan sát Hirschberg có thể gợi ý hướng, nhưng **cover-uncover mới cho biết mắt không bị che có refixation movement hay không** trong điều kiện test. Alternate cover dissociates hai mắt để bộc lộ tổng lệch; prism được dùng để neutralize movement và định lượng. Nếu người được khám không fixation ổn định hoặc không hợp tác, ghi hạn chế/không kết luận và cân nhắc phương pháp khám phù hợp do chuyên gia lựa chọn. Đừng suy mắt lệch chỉ từ “mắt trái ảnh có reflex ở vị trí khác”.

## 4. Định nghĩa hình học trong mã nguồn

`research/hirschberg_localization/geometry.py` tính `dx_px`, `dy_px`, khoảng cách pupil–reflex và các đại lượng chuẩn hóa theo bán kính iris nếu bán kính hợp lệ. Với hướng ảnh đã biết, hàm quy đổi thành `nasal_dx_px` theo bên OD/OS, đồng thời đảo dấu nếu ảnh mirrored. Mã nguồn để giá trị millimeter và clinical angle là null.

`research/hirschberg_localization/binocular_guard.py` yêu cầu pupil, reflex và iris diameter của **cả hai mắt**; đổi đường kính thành bán kính để chuẩn hóa vector. Nó trả vector của OD/OS trong khung camera đã bỏ lật gương, vector trung bình (`common`) và hiệu OD trừ OS (`difference`). Tệp tự ghi rõ đây là trục camera, **không phải trục nasal**, và `same_half_plane` là cờ toán học chứ không chứng minh fixation xiên hay hai mắt bình thường.

Trang web còn có hai gate quan trọng:

- `iris_radius_qc.py` chặn khi bán kính/đường kính hai mắt khác nhau quá ngưỡng cấu hình nghiên cứu (mặc định so sánh giới hạn 15%). Đây là QC ảnh/landmark, không phải tiêu chuẩn chẩn đoán.
- `reflex_roi_qc.py` kiểm tra reflex có nằm trong vùng iris/pupil/mi được định nghĩa hay không; vector pupil–reflex không vượt 0,4 bán kính; phản xạ sáng có ứng viên hợp lệ. Một điểm cực đại sáng chỉ là đề xuất, không phải reflex đã được xác nhận. Nếu một mắt fail, classifier bị chặn và trả `INCONCLUSIVE`.

## 5. Phần mềm hiện làm gì và dùng model nào?

### 5.1. Service CLI/backend

Điểm gọi: `scripts/infer_hirschberg.py` → `app/services/hirschberg_ai_service.py`.

| Thành phần | Cách dùng trong code |
|---|---|
| Bundle cấu hình mặc định | `app/models/research/hirschberg_candidate_v0.6_ensemble_v2.joblib` |
| Nhánh chính | Pipeline v0.5 trên feature của hai crop; contract pair gồm 365 đặc trưng (73 mỗi bên, ghép hai vector, hiệu, trị tuyệt đối hiệu và trung bình) |
| ONNX representation | `app/models/best_model.onnx`, được gọi trong trích xuất feature crop |
| Nhánh phụ v0.2 | 19 feature geometry + 16 đặc trưng EfficientNet-B0; yêu cầu geometry và EfficientNet hoạt động |
| Fusion | prior-normalized weighted fusion theo cấu hình bundle; ngưỡng mặc định tại nhánh v2 trong code là confidence 0,40 và margin 0,03 |
| Abstention | Trả `INCONCLUSIVE` nếu confidence hoặc margin dưới ngưỡng |
| Fallback | Nếu nhánh phụ lỗi, dự đoán từ v0.5; `modelId` đổi thành `hirschberg-candidate-v0.5-safe` và ghi `fallbackReason` |

Service hiện không phân đoạn/đánh dấu pupil và corneal reflex rồi áp trực tiếp quy tắc hướng Hirschberg để đưa ra **từng bên mắt lệch**. Feature extractor chứa một số đặc trưng pupil/reflex/iris và representation CNN, nhưng lớp cuối là phân loại ba nhãn. Khi không có landmarks đủ dài, code xử lý ảnh crop gần vuông như một crop; nếu không thì chia ảnh làm hai nửa theo heuristic. Không có bằng chứng trong hàm này rằng một face/eye detector chuẩn đã xác định hai mắt trước khi tạo crop.

### 5.2. Engine trang web thử nghiệm

Điểm gọi: `scripts/hirschberg_real_screening_page.py`. Trang có engine độc lập với CLI, nạp các checkpoint theo run và kiểm tra hash:

| Nhiệm vụ | Artifact được tham chiếu trong code |
|---|---|
| Classifier ảnh + geometry + mở khe mi | `screening_eyelid_branch_20261011_v1/candidate_final.pt` |
| Pupil | `pupil_color_features_20261012_v1/control_final.pt` (cùng các model pupil gốc/đối chiếu) |
| Iris bốn điểm | `iris_four_reviewed_20261011_v1/iris_four_final.pt` |
| Reflex crop | `crop256_human_review_20261010_v1/final.pt` |
| Phân đoạn contour mi | `eyelid_reviewed_20261011_v1/candidate_final.pt` |
| ROI seed | `eye_crop_192_v1/best.pt` |

Sau định vị, trang tính pupil–reflex và geometry hai mắt, đánh giá QC rồi mới gọi classifier khi guards cho phép. Kết quả là `HUMAN_REVIEW` với `class_proposal` và `uncalibrated_model_scores`, hoặc `INCONCLUSIVE`; không ghi diagnosis lâm sàng. Endpoint `/api/health` trả metadata model/hash/device.

Mã hiện khai báo `updated_pupil_classifier_pair_independently_evaluated=False` và `calibrated_probabilities=False`. Các endpoint khe mi là cực trị mask CNN, không được xác nhận là canthus giải phẫu. Từ ngày 15/10/2026, chủ dự án xác nhận toàn bộ ảnh đi qua luồng upload đã được cố định nhìn thẳng; record vì vậy lưu `fixation=confirmed` cùng nguồn xác nhận của protocol. Đây là metadata do người vận hành xác nhận, không phải kết quả suy luận từ still image, và không xác nhận lịch sử mirror/trái-phải.

### 5.3. Model định vị research riêng

`scripts/hirschberg_localizer.py` huấn luyện CNN heatmap dự đoán bốn tâm (pupil/reflex của hai mắt) cùng trạng thái visibility. Resize giữ tỉ lệ và lưu phép biến đổi nghịch đảo; nhãn điểm nhìn thấy dùng Gaussian heatmap loss; điểm che/không thấy được mask. Đây là model **định vị**, không phải classifier lâm sàng. Tài liệu run pilot ghi test error trung bình 5,070 px trên 90 target nhìn thấy thuộc 23 ảnh, nhưng số này chỉ áp dụng pilot/split đó; không mô tả model trong trang web là cùng một checkpoint.

## 6. Chạy thử trên ảnh dataset hiện có

### 6.1. Phương pháp tái tạo ví dụ

Tôi chọn một ảnh cho mỗi lớp từ `processed/hirschberg_localization_split_verified_v1.jsonl`, giới hạn ở ảnh `train`, được chấp nhận và có đủ bốn điểm pupil/reflex visibility visible. Ảnh được đọc từ bản sao trong `ai/hirschberg/datasets/harschberg_data_detect/`. Các điểm màu trên hình là điểm review lưu trong JSONL; đường trắng nối pupil với reflex. Sau đó mỗi ảnh được truyền vào đúng hàm service `predict_hirschberg` mà CLI sử dụng.

**Cảnh báo về leakage:** các ví dụ thuộc train split, không phải test độc lập. Chúng minh họa pipeline và failure mode; không dùng để ước lượng hiệu năng.

![Ảnh dataset có điểm review và kết quả service](figures/dataset_train_examples_review_overlay.png)

**Hình 2.** Ảnh cắt mắt từ dataset. Vàng: pupil; hồng: reflex; đoạn nối: vector review. Nhãn lớp là nhãn thư mục/review. Dự đoán service minh họa ở chân mỗi panel.

Các điểm review được ghi theo pixel nguồn. Dùng quy ước unmirrored của `geometry.py` (OD: nasal x cùng dấu dx; OS: nasal x đổi dấu), ba ảnh cho các vector sau:

| Nhãn nguồn | OD `(dx, dy)` px; nasal dx | OS `(dx, dy)` px; nasal dx | Scale iris |
|---|---:|---:|---|
| esotropia | `(0, −5)`; `0` | `(3, 0)`; `−3` | thiếu |
| exotropia | `(4, −8)`; `4` | `(−6, −8)`; `6` | thiếu |
| normal | `(6, 5)`; `6` | `(5, 2,8)`; `−5` | thiếu |

Các giá trị này mô tả annotation review của ảnh, không phải kết quả phân loại hay số đo góc. Bán kính iris chưa có nên không chuẩn hóa được theo `R`; do đó không thể so trực tiếp độ lớn giữa ảnh khác kích thước. Ví dụ exo có dấu nasal dương ở cả hai mắt trong frame đã quy ước, nhắc rằng nhãn thư mục và vài điểm annotation không đủ để xác nhận chẩn đoán.

### 6.2. Kết quả chạy service trên ba ví dụ

| Nhãn nguồn | Ảnh | Kết quả CLI | Model thực chạy | Nhận xét |
|---|---|---|---|---|
| esotropia | `esotropia_024.jpg` | `PREDICTED: ESOTROPIA`, confidence 0,5844, margin 0,2391 | v0.5 fallback | Khớp nhãn nguồn ở một ví dụ train |
| exotropia | `exotropia_006.jpg` | `PREDICTED: ESOTROPIA`, confidence 0,5742, margin 0,2544 | v0.5 fallback | Không khớp nhãn nguồn; confidence trên ngưỡng vẫn không đảm bảo đúng |
| normal | `normal_004.jpg` | `INCONCLUSIVE`, top score 0,4035, margin 0,0211 | v0.5 fallback | Abstention đúng vai trò: không tự biến thành normal hay strabismus |

Cả ba lệnh đều ghi log fallback: nhánh phụ không khởi tạo được do thiếu `timm` và `torchvision` trong môi trường. Pillow có sẵn; thông báo lỗi runtime liệt kê các dependency của nhánh theo nhóm. Vì vậy **không phải** dự đoán từ fusion v0.6 v2 đầy đủ. Artifact JSON của lần chạy có tại `reports/research_hirschberg_introduction_examples.json`.

Ba trường hợp cho thấy abstention hữu ích để tránh ép mọi ảnh vào lớp, nhưng threshold confidence/margin không tự khắc phục một classifier có nhầm lẫn có hệ thống. Trường hợp exo bị dự đoán eso là lý do phải đánh giá theo từng lớp, theo fixation/hướng ảnh và trên tập độc lập.

### 6.3. Benchmark đã lưu trong workspace

Báo cáo `reports/hirschberg_candidate_v0.6_ensemble_v2_eval.json` ghi benchmark 136 ảnh trên tập folder labels `harschberg_data_detect/`. Phần `v06_v2_ensemble` ghi 105 covered, 31 uncertain, coverage 0,7721; balanced accuracy 0,9461 và macro-F1 0,9484 trên các ảnh có dự đoán theo báo cáo. Recall được ghi: esotropia 0,9787; exotropia 0,8929; normal 0,9667. Báo cáo cũng ghi split huấn luyện/validation 109/27, không ghi một test độc lập ở benchmark này. Nhãn folder, lựa chọn threshold trên validation và cấu trúc split hạn chế ý nghĩa của kết quả; không diễn giải các chỉ số như hiệu năng ngoại kiểm.

So sánh trong cùng báo cáo: nhánh v0.5 bị abstain có coverage 0%; v0.2 eye-crop có coverage 100%, balanced accuracy 0,8151; v0.6 v2 tăng coverage lên 77,2% với điểm phân loại được báo cáo cao. Các con số này thuộc benchmark nội bộ trên cùng nguồn dữ liệu; phải đọc JSON và model card đi kèm, không so trực tiếp giữa các test độc lập chưa đồng nhất.

Tệp `reports/hirschberg_candidate_v0.6_ensemble_model_card.md` mô tả phiên bản v0.6 trước đó trên 136 ảnh có balanced accuracy 0,3576, macro-F1 0,3007, coverage 0,3309 và recall exotropia 0,0; nó cảnh báo không có participant ID trong dataset benchmark. Khác biệt lớn giữa model card đời trước và v0.6 v2 cho thấy cần kiểm tra protocol, artifact, split và cách tính metric trước khi công bố cải thiện như một kết luận tổng quát.

## 7. Nhận xét và khuyến nghị về phân loại hiện tại

### 7.1. Điểm hữu ích trong thiết kế

- Có `INCONCLUSIVE`/`HUMAN_REVIEW`, phản ánh việc ảnh hoặc geometry có thể thiếu và không bắt buộc ép một nhãn.
- Trang web có QC cho bilateral pupil/reflex, iris scale, vùng mi nhìn thấy và ROI reflex; nếu guard fail thì code không gọi classifier.
- Đầu ra trang web tách `class_proposal` khỏi `clinical_diagnosis` và ghi score chưa hiệu chuẩn.
- Hướng ảnh/mirror được đưa vào geometry thay vì mặc định đổi tên `image_left` thành OD/OS ở mọi trường hợp.
- Hash checkpoint, config và completion cho phép truy vết nhiều thành phần của web pipeline.

### 7.2. Rủi ro và sai lệch khái niệm

1. **Nhãn lớp không đồng nghĩa với đo Hirschberg.** Classifier ba lớp có thể học texture, crop, ánh sáng, thiết bị hoặc nguồn ảnh bên cạnh dấu hiệu alignment. Cần chứng minh phần geometry đóng góp có ý nghĩa bằng ablation và kiểm định ngoài.
2. **Thiếu nhãn mắt lệch và fixation eye.** Nhãn `esotropia/exotropia/normal` toàn ảnh không nói OD hay OS lệch, mắt nào đang fixation, tropia/phoria, luân phiên hay gián đoạn. Không thể đánh giá phân loại theo từng mắt chỉ bằng nhãn ba lớp.
3. **Ảnh đơn không cung cấp cover response.** Trục fixation, sự refixation sau che mắt và độ lệch khi dissociate cần quan sát động; ảnh tĩnh không đo được chúng. Still image không đủ để phân biệt tropia và phoria.
4. **Góc kappa và phản xạ không phải nhiễu nhỏ có thể bỏ qua.** Reflex nasal sinh lý, epicanthus/bridge, hình dạng giác mạc, kính, off-axis gaze và nhiều nguồn sáng gây giả dấu hiệu. Pseudostrabismus chưa được model web hỗ trợ như một lớp xác nhận.
5. **Hướng và coordinate frame cần nhất quán xuyên pipeline.** `geometry.py` có nasal-axis correction theo mắt; `binocular_guard.py` chủ động trả vector theo camera axes và nói “NOT nasal axes”. Mỗi phép so sánh cần ghi rõ frame, orientation, anatomical laterality và biến đổi mirror.
6. **Ngưỡng web là gate nghiên cứu.** `0,4R`, chênh iris 15% và luật `same_half_plane` không phải tiêu chuẩn lâm sàng đã được validate. Gate bảo vệ đầu vào có thể giảm sai landmark nhưng cũng có thể loại ảnh hợp lệ hoặc giữ ảnh sai; cần báo cáo coverage và lỗi gate.
7. **Bộ định vị, pupil và classifier chưa cùng cohort đánh giá độc lập.** Mã web tự ghi cặp pupil cập nhật/classifier chưa được đánh giá độc lập. Lỗi định vị có thể truyền sang vector rồi classifier; cần đánh giá end-to-end theo subject và cohort mới.
8. **Chỉ số benchmark v0.6 v2 chưa chứng minh tổng quát hóa.** Báo cáo dùng 136 ảnh và split train/val 109/27, không cho thấy holdout độc lập. Nếu metric tính trên ảnh huấn luyện hoặc nhãn nguồn chưa xác nhận, con số cao có thể lạc quan hoặc phản ánh nguồn dữ liệu.
9. **Xác suất và threshold cần calibration bên ngoài.** Abstention dựa trên confidence/margin chỉ có ích khi score, threshold và failure modes được đánh giá trên phân bố triển khai. Trang web khai báo scores uncalibrated; v0.6 v2 cần báo calibration theo split test/ngoại kiểm.
10. **CLI và web có thể cho đầu ra khác nhau.** CLI hiện chạy v0.5 fallback khi thiếu dependency, trong khi web nạp một tổ hợp checkpoint khác. UI/caller cần hiển thị modelId, fallback, version, image QC và vai trò research ở cạnh kết quả.

### 7.3. Thứ tự cải tiến đề xuất

**Ưu tiên 1 — Định nghĩa đầu ra có thể kiểm chứng.** Tách kết quả thành (a) chất lượng ảnh/không kết luận, (b) geometry pupil–reflex từng mắt cùng frame và uncertainty, (c) dấu hiệu alignment gợi ý, (d) lớp tổng thể nếu còn được giữ. Lưu bên giải phẫu, mắt fixation, gaze target, cover-test reference, distance/near, fixation condition, camera/light, mirror và người xác nhận. Không xuất “mắt bình thường” chỉ vì detector không thấy lệch.

**Ưu tiên 2 — Kiểm định phương pháp đo trước classifier.** Trên ảnh/video chuẩn hóa, đo độ lặp lại inter/intra-rater của pupil, reflex, iris scale và hướng ảnh. Đánh giá detector riêng theo px và tỷ lệ bán kính; phân tầng theo kính, ánh sáng, da, tuổi, camera, góc đầu, fixation và chất lượng. Khóa một protocol cho primary reflex và xử lý nhiều glint.

**Ưu tiên 3 — Tạo gold standard lâm sàng độc lập.** Mỗi người cần nhãn bác sĩ có protocol định nghĩa: tropia/phoria, eso/exo/vertical, OD/OS/alternating, fixation eye, góc/prism ở gần và xa, cover-uncover/alternate prism cover test, cycloplegic/refraction khi phù hợp và pseudostrabismus. Hai reviewer độc lập cùng adjudication; lưu bất đồng. Tách subject và thời gian/cohort để có internal holdout và external test.

**Ưu tiên 4 — So sánh baseline và ablation.** So sánh ảnh-only, pupil/reflex geometry-only, geometry + ảnh, và pipeline định vị end-to-end. Khóa test trước khi tune threshold. Báo cáo confusion matrix, recall/specificity từng lớp, sensitivity lác tổng hợp, calibration, coverage-risk curve, selective accuracy, subgroup metrics và confidence interval theo subject bootstrap. Báo cả tỷ lệ gate reject/landmark fail.

**Ưu tiên 5 — Quản lý model và runtime.** Ghim dependency/weights, log hash, từ chối fallback im lặng trong đánh giá; nếu fallback xảy ra phải tách kết quả theo model. Chuẩn hóa preprocessing, orientation và output schema giữa CLI/web. Chạy test mirror invariance, crop perturbation, repeated capture và device shift; xác nhận web engine độc lập trên cohort chưa dùng để train/select.

## 8. Kết luận nghiên cứu

Hirschberg hữu ích để quan sát bất đối xứng corneal reflex trong điều kiện fixation; quy tắc ngang gợi ý esotropia/exotropia chỉ có ý nghĩa sau khi xác định đúng mắt, hướng ảnh và nguồn fixation. Khi cần xác nhận mắt lệch và đo độ lệch, cover testing/prism testing là tham chiếu phù hợp hơn nếu người được khám hợp tác.[1][2]

Phần mềm có các thành phần đúng hướng cho nghiên cứu: localization, chuẩn hóa geometry, kiểm tra bilateral và cơ chế abstention. Tuy vậy, classifier hiện là phân loại ảnh/feature đa thành phần, chưa phải phép đo Hirschberg được xác nhận theo từng mắt. Chạy thực tế ba ảnh train cho thấy service fallback v0.5, có nhầm lớp exotropia thành esotropia và một ca không kết luận. Benchmark v0.6 v2 lưu trong workspace có coverage khá nhưng chưa có bằng chứng test/ngoại kiểm độc lập trong báo cáo. Bước nghiên cứu ưu tiên là xác lập nhãn lâm sàng theo từng mắt và fixation, chuẩn hóa capture, khóa split theo người, đánh giá end-to-end và external validation trước khi diễn giải thành hiệu năng sàng lọc.

## Tài liệu tham khảo

1. American Academy of Ophthalmology. **Pediatric Eye Evaluations Preferred Practice Pattern.** Phần corneal reflex assessment và cover testing; nêu corneal reflex asymmetry, hướng dịch chuyển trong eso/exotropia và cover test chính xác hơn. [AAO Journal — guideline abstract](https://www.aaojournal.org/article/S0161-6420%2822%2900866-1/abstract); [full text](https://www.aaojournal.org/article/S0161-6420%25252822%25252900866-1/fulltext/).
2. American Academy of Ophthalmology EyeWiki. **Cover Tests.** Mô tả cover-uncover để nhận diện tropia, alternate cover/prism và phép đo gần/xa. [AAO EyeWiki](https://eyewiki.aao.org/Cover_Tests).
3. American Academy of Ophthalmology EyeWiki. **Sensory and Motor Testing.** Hirschberg, Krimsky, góc kappa và hạn chế do reflex nasal sinh lý. [AAO EyeWiki](https://eyewiki.aao.org/Sensory_and_Motor_Testing).
4. American Academy of Ophthalmology EyeWiki. **Pseudostrabismus.** Cần loại trừ strabismus thật bằng khám vận nhãn/cover test; Hirschberg hỗ trợ khi trẻ không hợp tác. [AAO EyeWiki](https://eyewiki.aao.org/Pseudostrabismus).
5. Tài liệu trong workspace: `research/hirschberg_localization/geometry.py`; `binocular_guard.py`; `reflex_roi_qc.py`; `iris_radius_qc.py`; `screening_eyelid_branch.py`; `scripts/hirschberg_real_screening_page.py`; `app/services/hirschberg_ai_service.py`; `reports/hirschberg_candidate_v0.6_ensemble_v2_eval.json`; `reports/hirschberg_candidate_v0.6_ensemble_model_card.md`; `research/hirschberg_localization/README.md`.

## Phụ lục A — Artifact và tái tạo

- Hình sơ đồ: `docs/research/hirschberg/figures/hirschberg_direction_schematic.png`.
- Ảnh overlay dataset: `docs/research/hirschberg/figures/dataset_train_examples_review_overlay.png`.
- Kết quả JSON ba ảnh: `reports/research_hirschberg_introduction_examples.json`.
- Ảnh nguồn: `ai/hirschberg/datasets/harschberg_data_detect/{esotropia_harschberg,exotropia_harschberg,normal_harschberg}/`.
- Review/split: `processed/hirschberg_localization_split_verified_v1.jsonl`.
- CLI: `.\.venv312\Scripts\python.exe -B scripts/infer_hirschberg.py <đường_dẫn_ảnh>`.

Mỗi ảnh ví dụ giữ SHA256 và nhãn/split trong JSON phục vụ truy vết; kết quả model lưu đủ status, class, confidence, margin, probabilities, modelId và fallbackReason. Tọa độ review trong ảnh minh họa là nhãn đã lưu, không phải điểm model tự dự đoán trong lần chạy CLI này.

