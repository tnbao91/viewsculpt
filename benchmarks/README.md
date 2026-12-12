# Benchmark và hồi quy

Chạy từ gốc repo sau khi [cài môi trường](../README.md). Dùng `make workspace` trước khi chạy các thử nghiệm có dữ liệu local.

| Thư mục | Nội dung |
| --- | --- |
| [`datasets/`](datasets/README.md) | Manifest SHA-256 và phiên bản thư viện dùng cho bộ hồi quy. |
| `core/` | Lệnh chấm GLB, mẫu kiểm tra và các script nghiên cứu. |
| `legacy/` | Mã dựng hình và render CPU cũ. Chỉ nạp khi chạy các thử nghiệm lịch sử hoặc test hồi quy. |
| `history/` | [Kết quả nghiên cứu](history/history.md) và mô tả các thuật toán cũ. |
| `generators/` | Tạo hình, ảnh đầu vào và góc nhìn giữ riêng. |
| `evaluation/` | Đánh giá mesh, tính số đo và tổng hợp báo cáo. |
| `experiments/` | Các đợt nghiên cứu theo chủ đề. Một số script yêu cầu wheel hoặc dữ liệu của đúng đợt thử nghiệm. |

Tra tên trong [danh mục](CATALOG.md) rồi chạy `python benchmarks/launch.py TÊN_SCRIPT [tham số]`. Trình chạy tìm tên duy nhất trong các thư mục trên và cho phép import chéo. Ví dụ `python benchmarks/launch.py section` tạo ảnh mặt cắt từ các mesh benchmark đã lưu.

Khi thêm tiền tố mới, bổ sung vào `TOPICS` trong `scripts/catalog.py` rồi chạy `make catalog`. CI kiểm tra tên script và danh mục.

| Lệnh | Đầu vào và kết quả |
| --- | --- |
| `make check` | Ruff và bộ test mặc định. Không cần kho audit. |
| `make dataset` | Đóng gói các file đã xác minh theo [manifest v1](datasets/README.md). |
| `make regression-isolated` | Dùng ZIP đã xác minh trong thư mục tạm. |
| `make regression` | Bật `VIEWSCULPT_BENCH=1`, cần ảnh và mesh đã lưu trong `audit/` và `output/benchmarks/`. |
| `python scripts/restore_targets.py` | Khôi phục tám mesh chuẩn còn thiếu cho caps, fillet và partition nếu đã có đủ ảnh gốc. |

## Chấm một GLB đã xuất

```sh
source env.sh
python benchmarks/launch.py run output/sculta/seal.glb --images tests/fixtures/seal
```

Lệnh này chuyển tham số tới `viewsculpt evaluate` và không nạp các module cũ. Khi chạy thử nghiệm lịch sử, `launch.py` đăng ký các tên module cũ trong tiến trình benchmark để giữ tương thích với các script đã lưu. Các script `research_*` giữ lại quy trình thử nghiệm lịch sử, bao gồm cả tự sửa và sinh lại, ngoài luồng sản phẩm.

Các script nghiên cứu trong `experiments/`, `frozen`, `report` và `examples` phụ thuộc dữ liệu hoặc wheel của đợt nghiên cứu tương ứng. Các helper `research_geometry` và `research_maps` dùng cho kiểm thử hình học và đọc bản đồ lưu sẵn. Chúng không tải hay chạy AI.
