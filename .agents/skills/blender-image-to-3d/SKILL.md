---
name: blender-image-to-3d
description: Dựng hoặc chỉnh model 3D từ một ảnh hay nhiều góc tham chiếu bằng Blender Python trong ViewSculpt. Dùng khi người dùng chọn Blender Agent, yêu cầu image-to-3D bằng Blender hoặc muốn tiếp tục phương án C. Nếu chỉ chấm GLB, xuất scene đã duyệt hoặc đã chọn provider khác, dùng quy trình tương ứng trong README.
---

# Dựng hình từ ảnh với Blender

Dùng phương án C cho một bản dựng. Chỉ làm nhiều phương án khi người dùng muốn so sánh. Đọc [hướng dẫn Blender Agent](../../../integrations/blender/README.md#chạy-trên-mac) để lấy lệnh review và xuất từ gốc repo. Dùng Python cục bộ, không cần MCP hoặc dịch vụ tạo mesh.

## Phân tích ảnh và chiều sâu

- Mở các ảnh trước khi dựng. Xác định khối chính, tỷ lệ, điểm nối, phần bị che, bất đối xứng và đặc điểm nhận diện. Ghi ngắn gọn các kích thước quyết định hình dáng cùng giả định chưa kiểm chứng trong script hoặc ghi chú asset.
- Dùng PNG vuông, khung trực giao chung. Nếu cần thêm lề, giữ tỷ lệ và căn theo cùng hệ tọa độ. Với ảnh phối cảnh, nêu sai số do phối cảnh. Tránh chỉnh từng camera để che sai hình.
- Khi có nhiều góc, nối cùng một mốc qua các ảnh. Ví dụ với quai cốc, lấy vị trí hai đầu nối từ mặt trước, kiểm tra khoảng hở và độ dày từ bên và trên. Kiểm tra phần nào lộ ra ở mặt sau. Nếu các góc mâu thuẫn, ghi rõ góc ưu tiên và lý do.
- Với một ảnh, ước lượng chiều sâu từng khối, chỗ tiếp xúc và đường đi của bộ phận khuất. Kiểm tra giả định ở hai bên, sau và trên. Giữ bản phác, ảnh suy diễn và render ngoài thư mục ảnh đối chiếu. Không dùng góc suy diễn làm bằng chứng đo được.

### Quy đổi mốc vào Blender

Với khung vuông cạnh S và tâm pixel (u, v) tính từ góc trái trên, đặt h = 2u/S − 1, t = 1 − 2v/S. Mỗi góc cung cấp hai thành phần của mốc trong Blender. Mặt trước hướng −Y, chiều cao theo +Z.

| Ảnh | h | t |
| --- | --- | --- |
| front | X | Z |
| back | −X | Z |
| left | −Y | Z |
| right | Y | Z |
| top | X | Y |
| bottom | X | −Y |

Chỉ ghép mốc quan sát được. Một điểm cực trị trên đường bao có thể thuộc các phần bề mặt khác nhau khi đổi góc.

## Dựng và duyệt

Viết `build(references)` trong script riêng của asset. Hàm nhận từ điển tên góc và đường dẫn PNG tuyệt đối. Tạo hình trong scene trống ở khung −1 đến 1. Trình review quản lý camera, đèn, lưu scene và render.

1. Dựng khối chính và kiểm tra tỷ lệ, khoảng trống, độ nghiêng và trọng tâm.
2. Dựng khối phụ có chiều sâu. Với hình hữu cơ, dùng tiết diện thay đổi dọc đường cong, kiểm tra chuyển tiếp giữa các khối. Với vật cứng, tạo hốc, gờ và đường ghép trước khi bevel. Chỉ dùng đối xứng ở các phần thật sự đối xứng.
3. Thêm chi tiết nhận diện. Dùng UV hoặc màu bề mặt cho mảng phẳng. Với chi tiết nổi, kiểm tra điểm neo, khe hở, xuyên mesh và nhấp nháy do hai mặt trùng nhau. Giữ các bộ phận cần sửa riêng. Kiểm tra màu, độ nhám và texture có thể xuất sang glTF.
4. Chạy review vào thư mục phiên bản mới. Mở `review.html` hoặc xem từng PNG. So sánh ảnh thật với render cùng tên. Dùng góc xiên để kiểm tra độ nhô, hai bên để kiểm tra tiếp xúc, mặt sau để tìm lỗ và góc trên để kiểm tra bề dày. Sửa lỗi lớn trước, render lại và kiểm tra cả những góc đã ổn.
5. Dùng `./generate blender` với chính `scene.blend` đã duyệt. ViewSculpt chỉ đánh giá GLB cuối. Không dùng điểm để điều khiển vòng sửa mesh. Kiểm tra báo cáo hình học, nêu rõ góc có ảnh gốc và giới hạn của phép đo. Bàn giao script, scene, preview, GLB và báo cáo theo phạm vi yêu cầu.

Quy trình phân tích hình, dựng theo tầng và duyệt ảnh tham khảo [Blender Skills của arjun988](https://github.com/arjun988/blender-skills/blob/7b6c2b12b00c9774d4e504f785db32ce9761f250/.claude/skills/references/reference-image-match.md). Quy ước góc nhìn và xuất file theo ViewSculpt.
