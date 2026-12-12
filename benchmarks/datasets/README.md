# Bộ hồi quy v1

Bộ dữ liệu chứa 259 file mà các test hồi quy đọc trong lần chạy chuẩn, gồm 83 GLB, 135 PNG và 41 JSON. Dữ liệu thô khoảng 232 MiB, file ZIP khoảng 128 MiB. Bộ này dùng để kiểm tra kết quả đã lưu và chạy các phép thử hình học. Nó không bao gồm trọng số MoGe, toàn bộ nghiên cứu trong `audit/` hay dữ liệu để dựng lại mọi báo cáo.

## Chạy trên máy khác

Dùng Python 3.12 trên macOS Apple Silicon để khớp môi trường đã kiểm tra. Từ thư mục gốc repo, tạo môi trường mới nếu chưa có `.venv`.

```sh
uv venv --python 3.12
uv pip install -c benchmarks/datasets/constraints-macos-py312.txt -e '.[dev,surface,bench]'
make verify-dataset DATASET="/path/to/regression-v1.zip"
make regression-isolated DATASET="/path/to/regression-v1.zip"
```

Mặc định các lệnh đọc `.runtime/regression/regression-v1.zip`. ZIP nằm ngoài Git. Khi chuyển máy, mang theo file này cùng mã nguồn và manifest cùng phiên bản. File constraints ghi các phiên bản Python package đã kiểm tra trên macOS. Trên nền tảng khác cần kiểm tra lại khả năng cài các thư viện native.

`regression-isolated` kiểm tra danh sách file và SHA-256 trước khi chạy pytest trong thư mục tạm. Các test dùng package đã cài, không cần đọc thư mục `audit/` hoặc `output/benchmarks/` của máy. Lệnh báo lỗi nếu có ca bị bỏ qua. Để kiểm thử trực tiếp dữ liệu đang phát triển tại repo, dùng `make regression`.

## Đóng gói từ máy có dữ liệu gốc

Chạy `make workspace` rồi `make dataset` từ gốc repo. Các mục `audit/` trỏ tới dữ liệu nghiên cứu qua liên kết cục bộ. Các mục `results/` trong ZIP và manifest v1 vẫn giữ tên cũ nhưng được đọc từ `output/benchmarks/` trên ổ đĩa. Chương trình đọc đúng các đường dẫn trong [manifest](regression-v1.sha256). Nếu một file thiếu hoặc thay đổi, lệnh dừng và giữ nguyên file ZIP đã có. Nếu thiếu tám mesh chuẩn trong các nhóm keys51, caps52, fillet53 hoặc rib54, có thể thử `python scripts/restore_targets.py` khi còn đủ ảnh gốc.

Khi thêm mẫu mới, tạo phiên bản manifest riêng sau khi xem xét kết quả. Cập nhật đường dẫn trong `scripts/dataset.py` và `Makefile`, đóng gói lại và chạy toàn bộ test cô lập. Giữ manifest và ZIP cũ nếu cần đối chiếu các phiên bản. Tránh đưa dữ liệu riêng hay trọng số model vào Git.
