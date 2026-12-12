# ViewSculpt và các công cụ tạo GLB

```mermaid
flowchart TD
    U{Người dùng chọn đúng một công cụ}
    U -->|2mv| H[4 ảnh RGBA → Tencent shape pipeline]
    U -->|Sculta| S[Agent viết Sculta-Pipe → CLI strict và critique]
    U -->|img2threejs| I[Agent phân tích → spec → factory → review → GLTFExporter]
    H --> F[GLB cuối của công cụ đã chọn]
    S --> F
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
- Với Sculta và img2threejs, agent sở hữu khâu xây dựng và review. Lệnh xuất được dùng khi tác giả đã chọn nguồn cuối. Trình chạy không tự xác minh người dùng đã duyệt hết các pass.
- Sau khi tiến trình xuất kết thúc thành công, `generate` gọi `viewsculpt evaluate FILE.glb` cùng dữ liệu đối chiếu. Chạy trực tiếp công cụ bên ngoài trình chạy thì dùng lệnh đánh giá riêng. Không có tiến trình nền theo dõi thư mục.
- `src/viewsculpt/evaluation/observer.py` đọc hình học với `process=False`, giữ transform cảnh và bỏ qua texture. Không căn tâm, thay tỷ lệ, sửa đỉnh, chọn seed hoặc ghi GLB. Nếu SHA-256 thay đổi trong lúc chấm, không xuất điểm. CLI chỉ tạo báo cáo JSON mới hoặc in ra stdout.
- Các thử nghiệm cũ trong `benchmarks/core/research_*` và `benchmarks/legacy/` nằm ngoài luồng này. Không có phản hồi từ báo cáo về model.

## Trình xem độc lập

`viewer/index.html` mở GLB từ máy người dùng. Việc xoay, phóng to, xem lưới, đổi ánh sáng và cắt ngang chỉ tác động đến cảnh hiển thị. `viewer/pack.py` có thể nhúng các GLB được chỉ định vào HTML. Cả hai hoạt động độc lập với trình sinh model và trình chấm điểm.

## Cách đọc điểm

Khi chỉ có GLB, kiểm tra tọa độ hữu hạn, số đỉnh, tam giác, bounds, diện tích, mặt suy biến và cạnh biên hoặc cạnh thuộc hơn hai mặt. Đếm cạnh theo chỉ số đỉnh gốc nên đường nối UV tách đỉnh cũng có thể tạo cạnh biên. Không có ảnh thì `quality` là `null`.

Dùng PNG vuông cùng kích thước, từ 16 đến 2048 pixel. Ưu tiên ảnh có alpha, nếu không sẽ ước lượng nền đồng nhất theo viền ảnh. Camera trực giao nhìn từ +Z ở front, +Y hướng lên, khung chiếu từ −1 đến 1. Sai khác về tỷ lệ, góc và vị trí đều ảnh hưởng kết quả.

1. Render bằng Metal. Không chuyển sang CPU khi thiếu Metal. Việc đọc file, tính thống kê và điều phối vẫn dùng CPU.
2. Với từng ảnh, đo IoU, pixel thừa và thiếu, phân vị 95 của khoảng cách đường biên hai chiều. Nếu mesh nằm ngoài khung thì IoU bằng 0 và sai số biên bằng chiều rộng ảnh. Đo thêm sai số sáng tối và F1 chi tiết khi đủ dữ liệu. Đây là chỉ báo gián tiếp về bề mặt.
3. Dùng front, left, back và right để tính `score = 0.75 × mean_iou + 0.25 × min_iou − edge_p95_px / size`. Sai số biên là trung bình các góc. Khi đủ bốn góc, `silhouette_passed` yêu cầu trung bình ≥ 0,97 và thấp nhất ≥ 0,95. Top và bottom được báo riêng. Nếu thiếu góc, chỉ tính trên các góc ngang có sẵn hoặc các ảnh còn lại khi không có góc ngang. Trạng thái đạt khi ấy là `null`.
4. Khi có GLB tham chiếu, `--angles` chọn góc so sánh bổ sung, mặc định 37°. Đối chiếu đường bao, chiều sâu và pháp tuyến trên phần nhìn thấy. Không có vùng chung thì ghi `no_overlap`. Điểm đường bao không chứng minh chi tiết 3D chính xác.
