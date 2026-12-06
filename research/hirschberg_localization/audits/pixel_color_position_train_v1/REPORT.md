# Thử filter màu và map pixel — 12/10/2026

Đã chạy 4 nhánh độc lập trên 268 mắt thuộc tập train, dùng tâm CNN và ROI đã lưu từ thí nghiệm HSV cũ. Không train lại, không sửa nhãn, checkpoint hoặc pipeline đang sử dụng. Đây là thử nghiệm trên seed cũ, không phải đánh giá mô hình hiện tại hay hiệu quả trên tập test.

“Con ngươi” và “đồng tử” chỉ cùng vùng pupil; vùng bao quanh được gọi là mống mắt (iris). Mục tiêu của thí nghiệm là tìm ứng viên pupil và iris từ màu, cường độ sáng và tọa độ.

## Đã thực hiện

- `maps/*.npz`: map cho toàn bộ 268 crop mắt, giữ RGB gốc, HSV, Lab, L sau CLAHE và tọa độ `(x,y)` trong crop lẫn ảnh nguồn. Cả các crop không có ROI hợp lệ vẫn được lưu map.
- Trong ROI hợp lệ: lưu RGB/HSV/Lab/CLAHE và mask riêng cho từng nhánh. Màu gốc không bị thay đổi. ROI dựa trên seed CNN, không dựa vào nhãn tâm.
- Nhánh Lab L, CLAHE L và HSV V dùng Otsu để chọn vùng tối. Nhánh color_position dùng 3 cụm màu Lab kèm vị trí tương đối với seed CNN. Tất cả kiểm tra vùng liên thông, diện tích, hình dạng, độ tương phản và khoảng dịch tâm; bỏ vùng chạm biên và pixel sáng có độ bão hòa thấp.
- `results.json`: tọa độ dự đoán, lý do chấp nhận/từ chối, màu trung bình RGB/Lab, S/V trung bình và tọa độ pixel trung bình của các vùng ứng viên. Hue không lấy trung bình số học vì có tính tuần hoàn.
- `panels/*.png`: ảnh RGB, CLAHE và overlay. Nhãn tâm chỉ được dùng sau phân vùng để tính sai số và vẽ đối chiếu.

HSV và Lab dùng mã hóa uint8 OpenCV, không phải Lab vật lý: H=0..179; S/V=0..255; L/a/b=0..255. `source_xy[y,x]` cho biết pixel map nằm ở đâu trong ảnh nguồn, kể cả crop bị lật ngang. Ví dụ đọc một map: `np.load(path)`; lấy `rgb[y,x]` và `source_xy[y,x]`. Các mask có kích thước ROI; cần cộng offset `roi_xyxy[:2]` khi tra vào crop.

## Kết quả

Có 245 ROI hợp lệ; 23 mắt thiếu ROI/seed trong cache. Trong số 245 mắt đó, 244 có nhãn tâm nhìn thấy để đánh giá. Nếu nhánh từ chối, phép so sánh giữ nguyên tâm CNN cũ. Sai số dưới đây đo trên hệ tọa độ đầu vào 192px của CNN, có tính scale thực tế, không phải pixel ảnh nguồn.

| Nhánh | Chấp nhận /268 | Sửa tốt hơn / xấu hơn | Sai số trung bình trước → sau, cùng 244 mắt |
|---|---:|---:|---:|
| Lab L + Otsu | 9 | 6 / 3 | 2,875 → 2,866 px |
| CLAHE L + Otsu | 8 | 5 / 3 | 2,875 → 2,848 px |
| HSV V + Otsu | 4 | 2 / 2 | 2,875 → 2,873 px |
| Lab + vị trí, 3 cụm | 13 | 8 / 5 | 2,875 → 2,879 px |

Riêng 8 mắt được nhánh CLAHE chấp nhận, sai số trung bình giảm từ 1,668 xuống 0,836px. Đây là nhóm được chọn bởi điều kiện chấp nhận, không đại diện cho toàn bộ dữ liệu. Trên 244 mắt đánh giá, số mắt có sai số ≤2px tăng từ 113 lên 115. Chưa có kiểm định hoặc xác nhận trên tập độc lập; không kết luận cải thiện tổng quát.

## Giới hạn và quyết định

Cụm tối vẫn có thể chứa mống mắt tối, lông mi hoặc bóng mí. Màu trung bình không đủ để nhận biết ranh giới giải phẫu. Mask iris chỉ là cụm sáng trung gian, có thể chứa da và các vùng khác; không có nhãn mask iris/pupil để tính IoU/Dice. Nhánh color_position có median tốt hơn trong nhóm được chọn nhưng mean xấu hơn, cho thấy một số lần sửa làm sai lệch lớn.

Chưa đưa nhánh nào vào pipeline chính. Hướng này đã có công cụ và dữ liệu map để kiểm tra, nhưng lợi ích hiện tại nhỏ và tỷ lệ chấp nhận thấp. Bước phát triển tiếp theo cần ROI có biên mí/mống mắt tốt hơn và nhãn mask để đánh giá phân vùng; không nên gán mọi pixel ngoài vùng pupil là iris.

10 kiểm tra tự động đã qua: ảnh đều màu phải từ chối, vùng tối sát biên phải từ chối, ảnh đĩa tối có phản sáng phải tìm tâm gần đúng và loại pixel phản sáng, scale không hợp lệ phải báo lỗi. `completion.json` lưu kiểm tra hash các đầu vào được bảo vệ. Các kiểm tra giả lập không thay thế kiểm chứng trên ảnh thực.

Nguồn kỹ thuật: [OpenCV CLAHE](https://docs.opencv.org/4.9.0/d5/daf/tutorial_py_histogram_equalization.html), [OpenCV Otsu](https://opencv.org/image-thresholding-using-opencv/).
