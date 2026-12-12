# Kết quả nghiên cứu và giới hạn

Các con số thuộc từng đợt thử nghiệm, không đại diện cho mọi đầu vào.

Từ .68 đến .70, sai số độ sâu lòng trung bình trên bốn mẫu nón cụt mới giảm từ 29,66 xuống 1,04 px. Khi ảnh không phân biệt được chiều sâu, xem cảnh báo trong `multiview.cavity_depth`. Các số liệu chỉ áp dụng cho bộ ảnh tổng hợp đã kiểm tra.

Bản .67 cải thiện 17/22 ca hình trụ và nón cụt, gồm 4/6 ca mới. Lòng cốc vẫn có thể bị lấp đầy khi cách chia tam giác khác hoặc ảnh thiếu tín hiệu sáng tối.

Bản .66 cải thiện hình khối ở ba mẫu tròn gồm bốn bộ ảnh. Mới một trong bốn ca bổ sung cải thiện. Độ sâu lòng cốc còn sai lớn.

Bản .65 cải thiện 6/90 mesh, gồm 1/6 ca mới. Vật liệu có vân và các chân che khuất vẫn có thể gây sai hình học.

Bản .63 sửa bốn ca khó của .62 và cải thiện 5/10 ca mới cùng họ. Khi không đủ tín hiệu để xác định thứ tự chân, hình khối có thể sai dù khớp cả năm mask.

Bản .62 sửa ghế nghiêng đã tách đôi ở .61, cải thiện 4/8 ca mới cùng họ hình học. Trường hợp nhiều chân chồng nhau ở cả hai trục vẫn có thể dựng sai dù khớp toàn bộ đường bao.

Bản thử nghiệm .61 ghép các đoạn chân ở hai hướng vuông góc khi có đủ dữ liệu. Trong sáu ca mới, một ca cải thiện và năm ca giữ nguyên. Ghế nghiêng vẫn tách thành hai phần.

## Lỗi chiều sâu đã phát hiện

Bài frozen.py tạo một vật thể có hai hốc và ánh sáng từ dưới. Lần đầu mẫu này làm lộ lỗi đảo lồi lõm. Bộ giải relief.py hiện kiểm tra hướng sáng từ mép vát và giải lại chiều sâu nếu mâu thuẫn với normal dự đoán. Mẫu đã trở thành kiểm thử hồi quy sau khi điều chỉnh. Số đo riêng nằm trong results/frozen/features.json. Tên frozen là tên thư mục thử nghiệm, không hàm ý tập kiểm định mù.
