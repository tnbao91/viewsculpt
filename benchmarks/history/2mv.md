# Hunyuan3D-2mv trên Mac mini M4 16 GB

> Tài liệu lịch sử của pipeline thử nghiệm. Các lệnh và số đo dưới đây thuộc phiên bản cũ. Xem [cách chạy hiện tại](../../README.md).

ViewSculpt hiện chỉ dùng Hunyuan3D-2mv. Trong lần đo trước, [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) tạo được 5/5 GLB. Ở góc 37°, MoGe-2 có sai số độ sâu thấp hơn trên cả năm mẫu. 2mv giữ được lỗ xuyên của vòng và quai bát, nhưng làm lòng bát gần như phẳng. Ở mẫu seal, đường bao khớp 99% trong khi hốc giữa quá nông.

## Đo trên cùng góc 37° chưa thấy

| Phương án | Ảnh | IoU ↑ | Sai số độ sâu tương đối (px) ↓ | Lệch pháp tuyến ↓ | Tương quan chi tiết ↑ |
|---|---:|---:|---:|---:|---:|
| MoGe-2 | 5 | 0,9666 | 1,220 | 8,65° | 0,653 |
| Hybrid | 5 | 0,9664 | 1,225 | 8,69° | 0,660 |
| 2mv | 4 | 0,9542 | 3,233 | 13,66° | 0,354 |
| DA3 | 5 | 0,9102 | 5,119 | 22,93° | 0,148 |

| Mẫu | MoGe-2 (px) | 2mv (px) | 2mv từ đọc ảnh đến GLB |
|---|---:|---:|---:|
| Seal | 0,87 | 3,29 | 364 s |
| Otter | 1,87 | 2,28 | 290 s |
| Loop | 0,65 | 1,21 | 360 s |
| Bowl | 2,18 | 8,45 | 384 s |
| Panel | 0,53 | 0,94 | 338 s |

- Dùng lại các GLB từ lần so sánh DA3. Render toàn bộ bằng Metal, 192 × 192, cùng ánh sáng và camera trực giao. Mỗi mẫu có trọng số bằng nhau. Sai số độ sâu đã trừ trung vị chênh lệch trên vùng giao sau khi bỏ biên.
- 2mv nhận front, back và hai bên theo quy ước trái/phải của Tencent. Giữ nguyên trục GLB, căn tâm và một hệ số tỷ lệ chung từ khung bao bốn mask. Không dùng Top để căn chỉnh. Ba phương án cũ đã dùng Top. Đây là so sánh hai cấu hình đầu vào trên năm mẫu tổng hợp, chưa thể suy rộng sang ảnh thật hay mọi cấu hình 2mv.
- Một lượt mỗi mẫu, seed 42, FP16, 12 bước, guidance 5,5 và lưới 128. Trung bình 347 giây/mẫu, ngoài 6,2 giây nạp model một lần. Số đo suy luận Core ML trong báo cáo DA3 chưa gồm dựng mesh nên không dùng để tính tỷ lệ tốc độ.
- MPS chạy mạng, MLX chạy attention của DiT trên GPU. Dữ liệu đi qua bộ nhớ CPU giữa hai runtime. CPU vẫn xử lý ảnh đầu vào, marching cubes, ghi GLB và tính chỉ số. Render chấm điểm dùng GPU. Không có chế độ tự chuyển sang dựng hình CPU trong runner 2mv.
- Đỉnh cấp phát driver MPS lấy mẫu mỗi 0,2 giây khoảng 11,75 GiB. Đây không phải tổng RAM. Trong lượt hoàn tất, swap toàn máy có lúc hơn 11 GiB. Lượt thử MPS ban đầu đã phải dừng do áp lực bộ nhớ. Nên để dư dung lượng đĩa cho swap. Không đo máy 32 GB.
