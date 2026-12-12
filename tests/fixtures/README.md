# Dữ liệu mẫu

- `seal/` và `otter/` chứa năm PNG RGBA trực giao 192 × 192. Các ảnh được render bằng Metal từ `truth.glb` tương ứng trong bộ hồi quy v1, với ánh sáng của hàm `photo` tại [benchmarks/generators/fixtures.py](../../benchmarks/generators/fixtures.py).
- `otter/source.glb` là model nguồn cho bộ sinh hình học và kiểm thử viewer.
- `knight/input.webp` và `portrait/input.png` dùng trong [thử nghiệm dựng hình trước đây](../../benchmarks/core/examples.py).

Thư mục này chỉ chứa đầu vào dùng chung. Lưu kết quả chạy vào `output/` hoặc thư mục tạm của test.
