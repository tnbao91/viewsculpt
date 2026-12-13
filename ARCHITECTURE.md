# ViewSculpt và các công cụ tạo GLB

```mermaid
flowchart TD
    A0[Ảnh đã chuẩn bị và nguồn đã duyệt] --> P0{Input, công cụ và đường dẫn hợp lệ?}
    P0 -->|Không| Stop[Dừng trước khi xuất]
    P0 -->|Có| U{Người dùng chọn đúng một công cụ}
    U -->|Sculta| S[Agent viết Sculta-Pipe → CLI strict và critique]
    U -->|img2threejs| I[Agent phân tích → spec → factory → review → GLTFExporter]
    U -->|Blender Agent| P[Agent viết bpy → duyệt ảnh Metal → chọn scene.blend → xuất GLB]
    P --> F
    S --> F[GLB cuối của công cụ đã chọn]
    I --> F
    F -->|Tiến trình xuất thành công| A
    subgraph V[ViewSculpt đánh giá độc lập]
      A[Đọc GLB và SHA-256] --> B[Kiểm tra hình học]
      B --> C{Có dữ liệu đối chiếu?}
      C -->|Có| D[Render Metal trong hệ tọa độ gốc]
      R[Ảnh chuẩn hoặc GLB tham chiếu] --> D
      D --> E[Đo từng góc và tổng hợp]
      C -->|Không| K[Kiểm tra lại SHA-256]
      E --> K
      K -->|File không đổi| J[Báo cáo JSON]
    end
```

## Ranh giới thực thi

- `generate` chỉ khởi chạy một công cụ theo lựa chọn bắt buộc. Không có mặc định, chạy song song các model hoặc chuyển dự phòng. Nếu công cụ thất bại hoặc không xuất file, quy trình dừng trước khi chấm. Các lệnh tác giả riêng trong `integrations/` không gọi ViewSculpt.
- Với Sculta, img2threejs và Blender, agent sở hữu khâu xây dựng và review. Lệnh xuất được dùng khi tác giả đã chọn nguồn cuối. Trình chạy không tự xác minh người dùng đã duyệt hết các pass.
- Sau khi tiến trình xuất kết thúc thành công, `generate` gọi `viewsculpt evaluate FILE.glb` cùng dữ liệu đối chiếu. Chạy trực tiếp công cụ bên ngoài trình chạy thì dùng lệnh đánh giá riêng. Không có tiến trình nền theo dõi thư mục.
- `src/viewsculpt/evaluation/observer.py` đọc hình học với `process=False`, giữ transform cảnh và đọc cờ `doubleSided` theo từng primitive. Metal chỉ render mặt sau cho primitive hai mặt và đảo pháp tuyến ở phía sau. Màu texture không tham gia phép chấm. Không căn tâm, thay tỷ lệ, sửa đỉnh hoặc ghi GLB. Nếu SHA-256 thay đổi trong lúc chấm, không xuất điểm. CLI chỉ tạo báo cáo JSON mới hoặc in ra stdout.

## Blender Agent

[Quy trình Blender](integrations/blender/README.md) tách phiên dựng hình và phiên xuất. Agent đọc các ảnh đã tách, tạo script cho vật thể và kiểm tra ảnh trực giao cùng một góc xiên. Mỗi lần chạy review ghi scene và ảnh vào thư mục mới. Các thay đổi dựa trên quan sát của Agent diễn ra trước khi xuất. Cả hai phiên chỉ dùng object hiện trong viewport và được phép render ở view layer hiện hành, kể cả trạng thái của collection cha. Phiên xuất chỉ mở scene đã chọn, không chạy lại script dựng hình. Không cần kết nối tới phiên Blender tương tác của người dùng.

## Trình xem độc lập

`viewer/index.html` mở GLB từ máy người dùng. Việc xoay, phóng to, xem lưới, đổi ánh sáng và cắt ngang chỉ tác động đến cảnh hiển thị. `viewer/pack.py` có thể nhúng các GLB được chỉ định vào HTML. Cả hai hoạt động độc lập với trình sinh model và trình chấm điểm.

## Cách đọc điểm

Khi chỉ có GLB, kiểm tra tọa độ hữu hạn, số đỉnh, tam giác, bounds, diện tích, mặt suy biến và cạnh biên hoặc cạnh thuộc hơn hai mặt. Đếm cạnh theo chỉ số đỉnh gốc nên đường nối UV tách đỉnh cũng có thể tạo cạnh biên. Không có ảnh thì `quality` là `null`.

Dùng PNG vuông cùng kích thước, từ 16 đến 2048 pixel. Ưu tiên ảnh có alpha, nếu không sẽ ước lượng nền đồng nhất theo viền ảnh. Camera trực giao nhìn từ +Z ở front, +Y hướng lên, khung chiếu từ −1 đến 1. Sai khác về tỷ lệ, góc và vị trí đều ảnh hưởng kết quả.

1. Render bằng Metal. Không chuyển sang CPU khi thiếu Metal. Việc đọc file, tính thống kê và điều phối vẫn dùng CPU.
2. Với từng ảnh, đo IoU, pixel thừa và thiếu, phân vị 95 của khoảng cách đường biên hai chiều. Nếu mesh nằm ngoài khung thì IoU bằng 0 và sai số biên bằng chiều rộng ảnh. Đo thêm sai số sáng tối và F1 chi tiết khi đủ dữ liệu. Đây là chỉ báo gián tiếp về bề mặt.
3. Dùng front, left, back và right để tính `score = 0.75 × mean_iou + 0.25 × min_iou − edge_p95_px / size`. Sai số biên là trung bình các góc. Khi đủ bốn góc, `silhouette_passed` yêu cầu trung bình ≥ 0,97 và thấp nhất ≥ 0,95. Top và bottom được báo riêng. Nếu thiếu góc, chỉ tính trên các góc ngang có sẵn hoặc các ảnh còn lại khi không có góc ngang. Trạng thái đạt khi ấy là `null`.
4. Khi có GLB tham chiếu, `--angles` chọn góc so sánh bổ sung, mặc định 37°. Đối chiếu đường bao, chiều sâu và pháp tuyến trên phần nhìn thấy. Không có vùng chung thì ghi `no_overlap`. Điểm đường bao không chứng minh chi tiết 3D chính xác.


## Quản lý runtime

Wheel cung cấp `viewsculpt/manager.py` chạy độc lập với thư viện chuẩn Python. Ứng dụng chủ xác minh wheel, chọn thư mục riêng và giữ khóa sử dụng trong lúc chạy tác vụ dựng hình. Mọi thao tác ghi của manager lấy khóa `.viewsculpt.lock`. Mỗi lần cài tạo một thư mục mới bên cạnh bản cũ, kiểm tra mã băm, chạy thử các gói rồi thay liên kết tương đối `current` bằng `os.replace`. Chỉ dọn bản cũ do manager đánh dấu sở hữu sau khi kích hoạt. Không ghi tác phẩm vào các thư mục phiên bản.

Trạng thái thiết lập độc lập với điểm hình học. Một lần cài có thể chuẩn bị nhiều công cụ. Mỗi lần dựng vẫn dùng đúng công cụ đã chọn. Blender là phần mềm ngoài, cài đặt chỉ cung cấp skill và các script review, export. Các thao tác quản lý không gọi agent, không gửi ảnh và không thay đổi cấu hình sandbox của ứng dụng chủ.
