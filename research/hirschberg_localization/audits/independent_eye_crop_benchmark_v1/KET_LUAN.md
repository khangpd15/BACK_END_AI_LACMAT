# Kết luận benchmark crop pilot

Chưa thay crop mặc định và chưa train lại.

| Policy | Có proposal | Chứa đủ tâm visible | IoU trung bình trên proposal |
|---|---|---|---|
| Half-crop hiện tại | 16/16 | 16/16 | 0,212 |
| Haar eye | 10/16 | 9/16 | 0,288 |
| FaceMesh contour | 0/16 | 0/16 | Không có proposal |

Half-crop là khung cố định, không phải eye detector. IoU thấp do giữ nhiều vùng ngoài mắt. Proposal Haar chỉ chứa trung bình 77,3% diện tích bbox tham chiếu trên 10 ca có proposal; cao hơn IoU của half-crop không chứng minh crop tốt hơn khi 7/16 ca không giữ được đủ tâm hoặc không có proposal.

FaceMesh khởi tạo và chạy được, không tìm thấy mặt trên 13 ảnh nguồn crop. Đây là thất bại phát hiện trong pilot, không phải thiếu package. Không suy ra FaceMesh thất bại trên ảnh toàn mặt.

Ca Haar sai: `exotropia_132.jpg`, OS, [163,32,195,64]. Kiểm tra overlay `06_val_os.png` thấy khung cyan nằm trên vùng mí/da phía trên mắt; IoU bằng 0 và cả pupil/reflex ở ngoài. Không chọn lại candidate hay nới khung bằng GT.

Phân nhóm: nguồn cũ Haar có proposal 6/12, chứa tâm 5/12; nguồn thêm 25 người có proposal 4/4, chứa tâm 4/4 nhưng IoU trung bình chỉ 0,212. Bốn mắt này chưa đại diện cho toàn bộ nguồn mới.

6 tests PASS (3 benchmark + 3 bbox QC); 1.020 file được bảo vệ không đổi. Model, classifier, crop mặc định, ảnh, center annotations và split giữ nguyên; không chạy test holdout hoặc CNN inference.

Hướng tiếp theo: cần một nguồn bbox đủ tin cậy cho ảnh crop hai mắt. Có thể mở rộng bbox người chấm để xây detector mắt hoặc đánh giá một detector phù hợp với ảnh periocular; mỗi phương án cần protocol riêng trước khi đo. Không đủ dữ liệu để train detector bbox từ 4 mắt train pilot hoặc thay policy toàn pipeline bằng Haar hiện tại. Bbox người chấm OS của `unknow_jan.png` vẫn cần kiểm tra độ bao phủ khóe mắt trước khi dùng làm tham chiếu detector.
