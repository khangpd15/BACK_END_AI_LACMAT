# Đối chiếu nghiên cứu 2024 với pipeline Hirschberg hiện tại

Ngày: 2026-10-10. Đây là đánh giá kỹ thuật và đề xuất thí nghiệm; không thay đổi runtime, nhãn, checkpoint hay huấn luyện thêm.

## Tài liệu

Wu và cộng sự, *An artificial intelligence platform for the screening and managing of strabismus*, Eye (2024), DOI 10.1038/s41433-024-03228-5.

Nguồn: https://pmc.ncbi.nlm.nih.gov/articles/PMC11543679/

Tài liệu người dùng cung cấp mô tả crop bằng landmark Dlib, bỏ khoảng trống giữa mắt, ghép hai mắt, augmentation, ViT pretrained ImageNet và LDAM. Đây là classifier ảnh normal/strabismus, không phải mạng dự đoán tọa độ pupil/reflex. Vì vậy kết quả của bài không chứng minh rằng chuyển sang ViT sẽ sửa lỗi định vị hiện tại, cũng không thể chuyển độ chính xác của bài sang dữ liệu của dự án.

## Những khác biệt quyết định

- Bài có 5.894 ảnh phát triển và 300 ảnh test độc lập. Thử nghiệm ResNet mới nhất trong dự án có 109 ảnh duy nhất sau bỏ bản sao SHA, gồm 57 nor, 39 eso, 13 exo; tất cả được dùng làm TRAIN. Cả ResNet18 và ResNet50 khớp 109/109 TRAIN, chưa có bằng chứng tổng quát hóa tốt hơn. ResNet50 chậm khoảng 2,35 lần trong benchmark GPU đã lưu.
- Tăng normal ba lần trong bài nhằm xử lý normal là nhóm ít hơn. Trong bộ hiện tại normal nhiều nhất, exo ít nhất; không sao chép cách tăng normal đó.
- Bài mô tả stratified random split theo ảnh; phần phương pháp chưa làm rõ cách đảm bảo người độc lập giữa các tập. Dự án phải xác minh nhóm người trước khi đánh giá; không suy đoán tên ảnh là subject ID.
- Pipeline định vị hiện tại dùng letterbox192 và argmax heatmap. Với crop lớn, một ô heatmap tương ứng nhiều pixel nguồn. Sai số lượng tử/crop là giả thuyết cần đo, không phải nguyên nhân đã được chứng minh.
- Mask iris hiện tại là ước lượng hình học; không có ground truth segmentation đầy đủ. Tâm iris không được mặc nhiên coi là tâm pupil.
- QC reflex hiện có ngưỡng nghiên cứu chưa xác thực. Khoảng cách reflex lớn có thể là landmark lỗi hoặc ca lệch thật; không tự biến ngưỡng này thành luật sinh lý và xóa nhãn người chấm.

## Ưu tiên cải tiến — đề xuất của dự án, chưa áp dụng

| Ưu tiên | Thay đổi cần thử | Cách kiểm chứng |
|---|---|---|
| 1 | Đồng nhất crop giữa train và inference: dùng vùng mi/khóe mắt khi landmark hợp lệ, có padding; giữ tỷ lệ bằng letterbox, lưu affine và tọa độ nguồn. Tách crop cho định vị với crop cho classifier nếu cần. | Kiểm tỷ lệ crop thiếu mắt; paired pupil/reflex px, vector/iris, iris center/radius trên nhãn human review. Không kết luận chỉ bằng ảnh minh họa. |
| 2 | Thử định vị coarse-to-fine hoặc crop mắt chặt hơn với độ phân giải cao hơn, giữ đủ reflex và biên iris. Nếu dùng giải mã tọa độ dưới pixel, đánh giá riêng vì có thể bị ảnh hưởng bởi heatmap nhiều đỉnh. | So với baseline cùng nhãn, seed, kế hoạch train và số bước; báo lỗi từng landmark, visibility và ca thất bại. Không ép pupil vào tâm iris. |
| 3 | Thử classifier hai nhánh: đặc trưng hai mắt + geometry hợp lệ. Dùng vector cùng chiều và chênh lệch giữa hai mắt như đặc trưng, kèm visibility/quality mask. | So image-only với image+geometry trên cùng tập người. Hai mắt cùng lệch không đủ để tự kết luận nhìn xéo; giữ trạng thái không kết luận khi capture/landmark không đạt. |
| 4 | So weighted CE hiện tại với LDAM bằng một ablation chốt trước, dùng phân bố TRAIN thật. | Recall từng lớp, macro-F1, confusion matrix, calibration và khoảng tin cậy theo subject. Không chọn loss bằng TRAIN accuracy. |
| 5 | Xem Grad-CAM để tìm shortcut: kính, nền, vùng padding, nguồn ảnh. | Review cố định cả ca đúng và sai; attention vào mắt không chứng minh đã đo đúng phản xạ. |

LDAM tham khảo phương pháp gốc: https://arxiv.org/abs/1906.07413 và https://github.com/kaidic/LDAM-DRW . DRW là một phương án riêng trong tài liệu LDAM, không mặc nhiên là cấu hình đã dùng trong nghiên cứu Eye.

## Augmentation và tọa độ

Giữ ảnh gốc và intensity gốc cho glint. Có thể thử biến thiên photometric nhẹ cho nhánh appearance; không dùng CLAHE/sharpen để tạo ground truth reflex hoặc khiến ảnh mờ thành ảnh đạt chất lượng.

Mọi phép biến đổi hình học phải biến đổi đồng thời pupil, reflex, iris, vùng mi và phép ánh xạ về nguồn. Flip phải xử lý hoán đổi OD/OS và dấu vector; không xoay hai mắt độc lập. Tài liệu viết rotation "5%", đơn vị chưa rõ, không tự hiểu thành 5 độ. Không kéo ảnh dài thành hình vuông hoặc dùng head-pose warp để tạo phép đo Hirschberg mới không được kiểm chứng.

## Protocol tối thiểu trước khi so sánh

1. Freeze ảnh, human labels, manifest, subject groups và hash. Kiểm trùng SHA và near-duplicate giữa tập.
2. Xác minh subject ID; các ảnh đã train không được gọi lại là test độc lập. Nếu chưa xác minh được người, chỉ báo fit TRAIN, không công bố accuracy độc lập.
3. Chốt baseline, seed, bước train, điều kiện dừng, metric và cách chọn model trước khi chạy. Số fold phụ thuộc số người độc lập của lớp ít nhất; không mặc định đủ dữ liệu cho 5 fold.
4. So lần lượt một thay đổi: crop/độ phân giải cho localization; sau đó image-only so image+geometry; sau đó CE so LDAM. Giữ ResNet18/50 là baseline, chỉ thử ViT khi có phép đánh giá đáng tin cậy.
5. Báo localization riêng với classification: pupil/reflex paired px; vector/iris và iris radius khi scale hợp lệ; độ phủ, lỗi và INCONCLUSIVE. Classifier báo recall từng lớp, specificity theo định nghĩa rõ ràng, macro-F1, calibration và CI bootstrap theo subject.
6. Giữ tập người mới chưa dùng phát triển để đánh giá cuối. Không bỏ ca khó hoặc không kết luận khỏi báo cáo mà không nêu mẫu số và lý do.

## Điều không thể suy ra từ tài liệu

Không có bằng chứng rằng StyleGAN2-ADA cải thiện bộ hiện tại: bài này không dùng StyleGAN. Pilot trước chưa train GAN vì thiếu runtime/toolchain. Ảnh sinh cần được kiểm tra cả anatomy lẫn vị trí reflex trước khi dùng; nhãn geometry của ảnh sinh không tự được bảo toàn.

Bài không cung cấp giải pháp xác nhận giả lác cho classifier 3 lớp hiện tại. Chưa có nhãn tham chiếu lâm sàng giả lác thì không quảng bá khả năng phân biệt nhóm đó. Nhãn eso/exo/nor từ nguồn cần giữ provenance, không gọi mặc nhiên là chẩn đoán chuyên gia.

## Kết luận

Có các ý tưởng có thể kiểm chứng, ưu tiên crop nhất quán, định vị và dữ liệu đánh giá theo người trước khi tăng độ phức tạp mô hình. ViT/LDAM hoặc GAN không đảm bảo chính xác hơn. Hiện chưa có test độc lập để khẳng định ResNet50 hơn baseline, và classifier tốt trên TRAIN không sửa được geometry đầu vào sai.
