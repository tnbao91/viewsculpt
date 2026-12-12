# Kiểm tra, sửa mesh và chọn kết quả 2mv

> Tài liệu lịch sử của pipeline thử nghiệm. Các lệnh và số đo dưới đây thuộc phiên bản cũ. Xem [cách chạy hiện tại](../../README.md).

## Cách ra quyết định

1. Căn mesh từ bốn mask bên bằng một tỷ lệ chung và phép tịnh tiến. Metal render ra độ sâu và pháp tuyến từng góc. Tất cả lần sinh dùng cùng ảnh, cùng camera.
2. So biên của ảnh với biên render theo cả hai chiều, kể cả lỗ xuyên. Với mỗi cặp pixel biên gần nhất, dùng độ sâu render để tìm vị trí tương ứng trên bề mặt. Độ dịch nằm trong mặt phẳng ảnh. Mỗi góc chỉ đóng góp vào hai trục nhìn thấy.
3. Giới hạn độ dịch từng quan sát ở 0,05 đơn vị trong khung ảnh rộng 2 đơn vị. Tổng hợp trên lưới 65³, làm mượt Gaussian và nội suy đến các đỉnh. Giảm bước nếu có tam giác lật hoặc diện tích chiếu lên mặt ban đầu còn dưới 25%. Dừng nếu không có bước an toàn. Giữ nguyên kết nối tam giác. Kiểm tra này chưa loại trừ mọi giao cắt.
4. Điểm chọn bằng 0,75 × IoU trung bình + 0,25 × IoU thấp nhất − trung bình khoảng cách biên phân vị 95 chia cạnh ảnh. Bước mới phải tăng điểm, không làm IoU góc nào giảm quá 0,002 và không làm mất trạng thái đạt ngưỡng. Bước bị từ chối kết thúc lượt sửa.
5. Nếu chưa đạt cả hai ngưỡng, thử seed tiếp theo trong giới hạn. Đây là lần sinh độc lập, 2mv không nhận prompt chỉnh sửa hay bản đồ lỗi. Ưu tiên mesh đạt ngưỡng, sau đó xét điểm. Hai mesh bằng điểm thì giữ bản trước. Nếu worker lỗi sau khi có kết quả, giữ bản tốt nhất và ghi `worker_failed`. Lỗi lần đầu được báo trực tiếp.

## Đọc JSON

- `attempts[].history[0]` là điểm sau căn, trước khi sửa. Các phần tử sau ghi từng đề xuất và `accepted`. `selected_seed` cho biết lần sinh được chọn.
- `diagnostics` ghi IoU, số pixel thiếu/thừa, sai số biên P95 theo pixel và cặp điểm lệch xa nhất. `surface_xyz` là điểm trên mesh render, không phải tọa độ chuẩn của bộ phận bị thiếu.
- `shading_mae` đo sai số độ sáng sau khi khớp ánh sáng tuyến tính với pháp tuyến. `feature_f1` so các cạnh sáng tối bên trong vật thể với cạnh từ bề mặt đã chiếu sáng. Màu vẽ, bóng đổ và phản xạ có thể gây nhiễu. Thiếu tín hiệu thì chỉ số tương ứng có thể là null.
- Khi có bản đồ độ sâu chuẩn, truyền `depths={"front": z}` vào Python. Mảng NumPy hai chiều cùng kích thước ảnh, độ sâu theo pixel tăng về camera, nền là giá trị không hữu hạn. Sai số tuyệt đối trung bình được tính sau khi loại phần lệch trung vị. Chỉ số bề mặt và độ sâu chỉ phục vụ chẩn đoán, không dùng để quyết định sinh lại.
- IoU đánh giá vùng chiếu. Hình học bên trong, bộ phận bị khuất hoặc bị thiếu hoàn toàn có thể vẫn sai. Xem thêm góc chưa tham gia sửa và kiểm tra trực quan trước khi dùng asset.

## Đo trên năm mẫu

Chạy `python benchmarks/launch.py hunyuan_refine` trong môi trường đã có các ảnh ở `output/benchmarks/da3`, mesh 2mv seed 42 ở `output/2mv` và mesh chuẩn ở `output/benchmarks`. Benchmark đọc lại GLB đã lưu, dùng 5 bước sửa và đo trên GLB xuất ra. Hai góc 37° và Top không tham gia sửa hay chọn. Nếu có thêm mesh seed 43 của Otter ở `output/benchmarks/refinement/otter/seed43`, một phép thử riêng đặt mục tiêu trung bình 1,0 để buộc so hai seed.

| Chỉ số trung bình | Trước | Sau |
| --- | ---: | ---: |
| IoU 37° | 95,42% | 97,24% |
| Sai số độ sâu tương đối 37° | 3,233 px | 3,049 px |
| Lệch pháp tuyến 37° | 13,66° | 12,38° |
| Tương quan chi tiết 37° | 0,354 | 0,381 |
| IoU Top | 90,66% | 94,63% |
| Sai số độ sâu tương đối Top | 1,313 px | 0,799 px |
| Tương quan chi tiết Top | 0,606 | 0,526 |

Cả năm mẫu tăng IoU ở 37°. Panel tăng sai số độ sâu từ 0,94 lên 1,10 px. Bowl vẫn sai 8,37 px dù đường bao khớp tốt. Các mẫu tổng hợp này chưa đại diện cho ảnh chụp thực tế.
