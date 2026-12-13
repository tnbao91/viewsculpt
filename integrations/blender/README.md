# Blender Agent

Agent đang làm việc với bạn dựng scene bằng Python của Blender. Repo cung cấp lệnh dựng bản nháp, render để duyệt và xuất bản đã chọn. Không cần Layer, token API hay máy chủ riêng. Chỉ chạy script đáng tin cậy vì Python trong Blender có quyền truy cập file trên máy.

## Quy trình cho Agent

Khi dựng hoặc sửa model từ ảnh, dùng [`$blender-image-to-3d`](../../.agents/skills/blender-image-to-3d/SKILL.md) theo phương án C. Nếu agent không tự nạp skill, đọc trực tiếp file trên. Với scene đã duyệt sẵn, có thể chuyển thẳng đến lệnh xuất.

1. Mở các ảnh PNG đã đặt tên theo vị trí camera. Xác định trục, tỷ lệ, chi tiết đối xứng và các phần không thấy rõ. Nếu có ảnh đối chiếu mâu thuẫn, ghi lại giả định. Dùng ảnh cùng khung trực giao, không tự crop riêng từng ảnh.
2. Viết script trong thư mục làm việc của asset, ví dụ `output/blender/chair/model.py`. Định nghĩa `build(references)`, nhận từ điển tên góc nhìn và đường dẫn PNG tuyệt đối. Hàm tạo mesh trong scene trống. Dùng Blender +Z hướng lên, mặt trước hướng −Y, khung hình từ −1 đến 1. Tách các bộ phận cần chỉnh sửa, gán vật liệu và UV phù hợp. Chỉ tạo đối tượng thuộc asset.
3. Chạy lệnh review dưới đây với thư mục phiên bản mới. Mở `review.html` để đối chiếu từng PNG với ảnh cùng tên, kiểm tra thêm `oblique.png` để phát hiện sai chiều sâu. Sửa script và chạy lại nếu cần. Đừng dùng điểm ViewSculpt để điều khiển vòng lặp.
4. Khi đã duyệt, truyền chính `scene.blend` của phiên bản đó vào `./generate blender`. Có thể dùng file Blender đã tự chỉnh sửa và lưu bằng tay hoặc qua Blender MCP. Nếu chỉnh scene thủ công, duyệt lại trong Blender trước khi xuất.

## Chạy trên Mac

Chạy từ gốc repo. Đã thử trên Blender 5.3.1 Apple Silicon. Thay `work/images` bằng thư mục ảnh của bạn và `work/model.py` bằng script có hàm `build(references)` đã chuẩn bị ở bước 2.

```sh
export BLENDER_BIN="${BLENDER_BIN:-/Applications/Blender.app/Contents/MacOS/Blender}"
"$BLENDER_BIN" -b --factory-startup --disable-autoexec --python-exit-code 1 \
  -P integrations/blender/review.py -- work/images \
  work/model.py output/blender/demo-v1
```

Trang review ghép từng ảnh gốc với render cùng góc. Blender luôn render trước, trái, sau, phải, trên và góc xiên. Góc đáy được thêm khi có `bottom.png`. Các góc trực giao thiếu ảnh gốc nằm ở phần kiểm tra bổ sung. Giữ riêng thư mục ảnh gốc khi chạy `./generate blender`.

Review dùng Cycles với GPU Metal, tắt thiết bị CPU. Thiếu Metal thì dừng. Lần đầu Blender có thể cần vài phút biên dịch shader. Camera trực giao và đèn xem thử được thêm sau khi lưu scene. Output cần là thư mục mới. Nếu render lỗi giữa chừng, chỉ dùng bản đã có đủ ảnh và đã được duyệt.

```sh
./generate blender work/images output/blender/demo-v1/scene.blend output/blender/demo.glb
```

Bước xuất chạy Blender trong tiến trình riêng với auto-execution tắt. File nguồn không bị ghi lại. Đầu ra là GLB tĩnh từ các đối tượng hiện trong viewport và được phép render ở view layer đang dùng, kể cả trạng thái collection cha, áp dụng modifier, chuyển sang Y-up, không xuất camera, ánh sáng hay animation. Ẩn các đối tượng tham chiếu và kiểm tra texture ngoài trước khi xuất. ViewSculpt đọc GLB và ảnh chuẩn rồi ghi `demo.viewsculpt.json`.

Biến `BLENDER_BIN` chỉ đường dẫn executable. Nếu không đặt, lệnh xuất tìm `blender` trong PATH rồi thử vị trí mặc định trên macOS.
