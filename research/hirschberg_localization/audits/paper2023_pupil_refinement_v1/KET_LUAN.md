# Kết quả tối ưu dựa trên Karaaslan2023

Đã thêm module nghiên cứu scripts/hirschberg_paper_pupil_refinement.py, protocol
freeze trước benchmark, và benchmark ba nhánh: CNN gốc, HSV/min-circle không
hiệu chỉnh, HSV/min-circle có hiệu chỉnh boundary gần reflex. Không train lại.

**0/46 proposals được chấp nhận** ở cả hai nhánh:18 contour chạm mép ROI,
21 không đạt shape/area gate,6 seed window vượt crop,1 không có contour.
Không nới thresholds sau khi nhìn validation. Các nhánh đều fallback về CNN;
vector/iris giữ0.153111, pupil paired3.676274px, reflex2.205184px.
Delta0, CI[0,0] chỉ phản ánh fallback tạo predictions giống hệt nhau; **không**
phải CI cho độ chính xác của thuật toán HSV được chạy thành công.

Chưa có cải thiện được chứng minh. Không tích hợp module vào runtime hoặc
promote model. Không kết luận bài nghiên cứu sai hay image-processing vô ích:
CNN seed window của biến thể này khác iris ROI từ FaceMesh trong bài, và gates
được thêm có thể loại proposal đúng. Các nguyên nhân cần kiểm tra gồm ROI,
mask không tách pupil với iris/mi, source bị méo tỷ lệ và capture khác nguồn bài.

Bài cung cấp hướng hữu ích: định vị iris độc lập trên ảnh full-face gốc, tách
pupil thật khỏi iris center, xử lý phản xạ làm biến dạng contour. Với project:
- Giữ ảnh gốc RGB và aspect ratio; lưu offset/flip/letterbox để truy ngược.
- Không suy tâm pupil từ MediaPipe iris center. Iris landmarks phục vụ ROI/scale;
  pupil vẫn cần localization/QC riêng.
- Thu thêm dữ liệu gốc cùng cách chụp và đa người; ghi camera/lens/flash/distance/
  lighting/session. Review pupil visibility và đốm reflex nguồn sáng chính.
- Trước pilot tiếp theo, kiểm tra ROI/mask trên TRAIN hoặc ảnh mới thuộc train,
  không nới gates trên23 validation đã xem để tìm gain. Không mở test/fullface12.
- Đánh giá detection coverage và vector errors cho toàn cohort, không chỉ ca
  contour thành công; crop/detection failure phải được ghi rõ.

Paper Table1:88 bệnh nhân lác, pupil đúng79 mắt phải/80 mắt trái, reflex87/88
mỗi bên. Đó không phải accuracy classifier eso/exo/normal và không so trực tiếp
với error/iris của project. Phần kết luận của bài đảo số80/79 so với Table1 và
abstract; sử dụng Table1/abstract khi trình bày sample counts. Bài không mô tả
subject-disjoint train/val/test cho detector mới; MediaPipe là model có sẵn.

Eq9-12 dùng giả định opposing pupil diameters bằng nhau; nói mọi hình thoi có
diagonals bằng nhau là không đúng tổng quát. Không đưa giả định này hoặc quy
đổi iris radius45 độ/±2 độ thành calibration lâm sàng của project. Không suy
ra chẩn đoán, không thay classifier hoặc ánh xạ sang độ/prism.

3 phantom tests đã pass trước benchmark. Protected source/images/annotations/
checkpoints/reports giữ nguyên; hashes và rejection details trong config.json,
protected_before.json, completion.json. Đọc REPORT.md và protocol để thấy đúng
khác biệt giữa paper và implementation. Module chỉ là experimental proposal.
