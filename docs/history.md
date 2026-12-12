# Kết quả nghiên cứu và giới hạn

Các đường dẫn dưới đây trỏ tới dữ liệu cục bộ trong `audit/`. Các con số thuộc từng đợt thử nghiệm, không đại diện cho mọi đầu vào.

[Audit .70 · Ánh sáng và độ sâu lòng](../audit/joint70/release/README.md) · [Xoay và cắt 10 bộ](../audit/joint70/release/orbit.html) · [38 bộ .68](../audit/rings68/release/orbit.html)

Từ .68 đến .70, sai số độ sâu lòng trung bình trên bốn mẫu nón cụt mới giảm từ 29,66 xuống 1,04 px. Khi ảnh không phân biệt được chiều sâu, xem cảnh báo trong `multiview.cavity_depth`. Các số liệu chỉ áp dụng cho bộ ảnh tổng hợp đã kiểm tra.

[Audit .67 · Độ sâu lòng cốc](../audit/vessel67/release/README.md) · [Xoay 22 bộ](../audit/vessel67/release/orbit.html) · [Sáu ca mới](../audit/vessel67/release/transfer.png)

Bản .67 cải thiện 17/22 ca hình trụ và nón cụt, gồm 4/6 ca mới. Lòng cốc vẫn có thể bị lấp đầy khi cách chia tam giác khác hoặc ảnh thiếu tín hiệu sáng tối.

[Audit .66 · Bình tròn và rãnh](../audit/radial66/release/README.md) · [Xoay 9 bộ](../audit/radial66/release/orbit.html) · [Lỗi lòng cốc](../audit/radial66/release/cavity.png)

Bản .66 cải thiện hình khối ở ba mẫu tròn gồm bốn bộ ảnh. Mới một trong bốn ca bổ sung cải thiện. Độ sâu lòng cốc còn sai lớn.

[Audit .65 · Ánh sáng và hình khối](../audit/cross65/release/README.md) · [Xoay 11 bộ](../audit/cross65/release/orbit.html) · [Kiểm tra ảnh có texture](../audit/cross65/release/materials.png) · [Vòng .64](../audit/light64/release/README.md)

Bản .65 cải thiện 6/90 mesh, gồm 1/6 ca mới. Vật liệu có vân và các chân che khuất vẫn có thể gây sai hình học.

[Audit .63 · Phân biệt chân bị che bằng RGB](../audit/cues63/release/README.md) · [Xoay 14 bộ](../audit/cues63/release/orbit.html) · [Hai vật thể cho cùng năm ảnh](../audit/cues63/release/identical.png)

Bản .63 sửa bốn ca khó của .62 và cải thiện 5/10 ca mới cùng họ. Khi không đủ tín hiệu để xác định thứ tự chân, hình khối có thể sai dù khớp cả năm mask.

[Audit .62 · Trục chân bị che khuất](../audit/axis62/release/README.md) · [Xoay 15 mẫu](../audit/axis62/release/orbit.html) · [Tám ca mới](../audit/axis62/release/transfer.png)

Bản .62 sửa ghế nghiêng đã tách đôi ở .61, cải thiện 4/8 ca mới cùng họ hình học. Trường hợp nhiều chân chồng nhau ở cả hai trục vẫn có thể dựng sai dù khớp toàn bộ đường bao.

[Audit .61 · Chân bị che khuất](../audit/evidence61/release/README.md) · [Xoay 54 mẫu](../audit/evidence61/release/orbit.html) · [Sáu ca mới](../audit/evidence61/release/transfer.png)

Bản thử nghiệm .61 ghép các đoạn chân ở hai hướng vuông góc khi có đủ dữ liệu. Trong sáu ca mới, một ca cải thiện và năm ca giữ nguyên. Ghế nghiêng vẫn tách thành hai phần.

[Audit .60 · Chân và nhánh khuất](../audit/trace60/release/README.md) · [Xoay từng mẫu](../audit/trace60/release/orbit.html) · [Đối chiếu với .58](../audit/trace60/release/compare.png)

[Audit .57 · So sánh năm góc nhìn](../audit/general57/release/README.md) · [Xoay 31 ca](../audit/general57/release/orbit.html) · [Ảnh trước và sau](../audit/general57/release/compare.png)

## Lỗi chiều sâu đã phát hiện

Bài frozen.py tạo một vật thể có hai hốc và ánh sáng từ dưới. Lần đầu mẫu này làm lộ lỗi đảo lồi lõm. Bộ giải relief.py hiện kiểm tra hướng sáng từ mép vát và giải lại chiều sâu nếu mâu thuẫn với normal dự đoán. Mẫu đã trở thành kiểm thử hồi quy sau khi điều chỉnh. Số đo riêng nằm trong results/frozen/features.json. Tên frozen là tên thư mục thử nghiệm, không hàm ý tập kiểm định mù.
