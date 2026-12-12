# So sánh ba cách dựng mesh

> Tài liệu lịch sử của pipeline thử nghiệm. Các lệnh và số đo dưới đây thuộc phiên bản cũ. Xem [cách chạy hiện tại](../../README.md).

| Backend | Cách dựng | Giới hạn |
| --- | --- | --- |
| `2mv` | Hunyuan3D-2mv suy luận từ bốn ảnh, chạy MPS và MLX | Cần model riêng và nhiều bộ nhớ. Có thể thử lại bằng seed khác. |
| `sculta` | ViewSculpt lấy đa giác ngoài và các lỗ từ mask. [Sculta](https://github.com/wrong-nebula/sculta) đùn từng đa giác và lấy giao của các khối bằng Sculta-Pipe. | Mỗi hình chiếu phải liền khối. Biên phức tạp có thể bị trình kiểm tra hình học từ chối. |
| `img2threejs` | Gọi trực tiếp [visual_hull.py](https://github.com/img2threejs/img2threejs/blob/fe2b55080d5413cfd7adfa46168e8afca69e493a/forge/stage3_build/visual_hull.py) để khắc lưới voxel 32³ và trích bề mặt. | Có bậc thang và mất chi tiết mảnh. Đây là một module của dự án, chưa tích hợp quy trình agent viết mã Three.js. |

Hai công cụ hình học chỉ đọc vùng vật thể trong ảnh. ViewSculpt lật ngang mask sau và phải rồi lấy giao lần lượt với mặt trước và trái. Cách này yêu cầu ảnh trực giao cùng tâm và tỷ lệ. Các hốc không hiện trên đường bao sẽ bị lấp. Chẳng hạn, Sculta có thể tạo lỗ xuyên của vòng nhưng không suy ra độ sâu lòng bát.

## Đo trên năm mẫu tổng hợp tại góc 37° giữ riêng

| Backend | IoU 4 góc | IoU thêm Top | Sai số sâu thêm Top | Tam giác trung bình thêm Top |
| --- | ---: | ---: | ---: | ---: |
| 2mv | 97,24% | 98,08% | 2,84 px | 87.199 |
| Sculta | 84,50% | 89,12% | 5,06 px | 859 |
| img2threejs | 83,93% | 87,01% | 5,57 px | 3.865 |

Chạy `python benchmarks/launch.py providers_compare` khi đã có bộ ảnh trong `output/benchmarks/da3`, mesh chuẩn trong `output/benchmarks` và mesh thô 2mv trong `output/2mv`. Báo cáo HTML và CSV được ghi vào `output/benchmarks/providers`. Benchmark dùng lại 2mv seed 42, dựng mới Sculta và img2threejs, thử tối đa năm bước sửa chung trên từng mesh. Không dùng ảnh 37° để dựng hoặc chọn mesh. Các kết quả này chỉ phản ánh hai cách chuyển mask sang hình học đã tích hợp, chưa đánh giá khả năng dựng thủ công hay quy trình agent của hai dự án.
