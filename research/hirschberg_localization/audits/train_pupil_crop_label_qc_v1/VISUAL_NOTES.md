# Quan sát sơ bộ — cần human QC, không tự sửa nhãn

Đã xem contact sheet6 ca pupil error cao nhất trong queue và ảnh source
esotropia_110.jpg. Hai mắt source vẫn xếp trái/phải; hình dạng mắt bị kéo
dọc/hẹp bất thường. Vì vậy **không kết luận ảnh xoay90 độ**, không tự rotate.
Cần kiểm tra khả năng biến dạng tỷ lệ từ preprocessing cũ hoặc ảnh nguồn.
Letterbox hiện tại giữ tỷ lệ của stored image, không phục hồi ảnh nguồn đã méo.

| Review ID | Train case | Điều cần xác nhận |
|---|---|---|
| 13 | esotropia_110 OS | Hình dạng mắt/source có biểu hiện méo tỷ lệ; pupil error input59.84px, retained trước đó3.80 inputpx. Đây cũng là regression sau fine-tune, không đủ bằng chứng nhãn sai. |
| 15 | esotropia_141 OD | Hình dạng mắt kéo dọc tương tự. Không tự sửa preprocessing/source. |
| 24 | unknow_cuong OD | Pupil tối, nhiều highlight/phản xạ; hai GT centers trùng nhau đã được người dùng xác nhận trước. Không coi zero-vector là lỗi. Cần xác nhận pupil discernibility và tâm đồng tử trong review. |
| 10 | exotropia-11-before OS | Pupil bị mi che một phần; eye không có đủ hai GT-visible points. Cần kiểm tra visibility và định nghĩa pupil center, không ép đoán. |
| 21 | unknow_jai OS | Pupil tối/nhỏ, cần xác nhận tâm trên source so với input192. |
| 16 | unknow_jan OS | Mi che/phản xạ có thể làm khó phân biệt pupil; cần người review. |

Những mô tả thị giác trên là giả thuyết QC, không phải nhãn lỗi đã xác nhận.
Không dùng các ảnh này để suy ra chẩn đoán lác hoặc loại dữ liệu tự động.

Top5 mắt chiếm91.08% pupil MSE trên **train, source pixels** của matched192.
Ca cuong OD (214.55 sourcepx) chi phối chỉ số; các nguồn có resolution rất khác
nhau nên con số này không phản ánh tỷ lệ lỗi trên validation hoặc tầm quan trọng
tương đối giữa nguồn. Queue được xếp theo input192 error để giảm lệch resolution.

Từ audit đầy đủ:0 visible GT ngoài half crop; roundtrip tối đa8.04e-14px;
không pupil margin<5 inputpx; không iris diameter<16 inputpx trên113 mắt có
scale hợp lệ. Các phép kiểm tra này **không chứng minh crop tốt**: vẫn có thể
mất eye context, chứa background thừa, pupil nhỏ/khó nhìn hoặc source bị méo.
89 mắt có GT separation<Gaussian sigma2.5; đây là đặc điểm dữ liệu, không bằng
chứng cần tách hai tâm hay đổi loss.155 mắt chưa có scale hợp lệ để kiểm tra size.

Bước cần hoàn tất: review30 mắt bằng tool, gồm20 high-error và10 random controls,
đánh giá ảnh trước/nhãn sau. Người review có thể đã thấy nhãn trong lần chấm cũ;
đây không phải một nghiên cứu hoàn toàn blinded. Nếu nhãn bị nghi ngờ, giữ nguyên
đến khi xác nhận. Nếu ảnh bị méo thật, ưu tiên tìm bản nguồn không méo; nếu pupil
không thấy rõ, xác nhận visibility thay vì ép localization. Sau QC mới quyết định
sửa nhãn/crop hay thu thêm ảnh mới. Chưa train lại hoặc đổi sampling/loss.
