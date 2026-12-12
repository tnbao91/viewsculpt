# Benchmark và hồi quy

Chạy từ gốc repo sau khi [cài môi trường](../README.md). Dùng `make workspace` trước khi chạy các thử nghiệm có dữ liệu local.

| Thư mục | Nội dung |
| --- | --- |
| `core/` | Luồng chạy chính, mẫu kiểm tra riêng và ví dụ. |
| `fixtures/` | Tạo hình, ảnh đầu vào và góc nhìn giữ riêng. |
| `evaluation/` | Đánh giá mesh, tính số đo và tổng hợp báo cáo. |
| `experiments/` | Các đợt nghiên cứu theo chủ đề. Một số script yêu cầu wheel hoặc dữ liệu của đúng đợt thử nghiệm. |

Tra tên trong [danh mục](CATALOG.md) rồi chạy `python benchmarks/launch.py TÊN_SCRIPT [tham số]`. Trình chạy tìm tên duy nhất trong các thư mục trên và cho phép import chéo. Ví dụ `python benchmarks/launch.py section` tạo ảnh mặt cắt từ các mesh benchmark đã lưu. Các lệnh cũ `python bench/run.py`, `python bench/frozen.py`, `python bench/report.py` và `python bench/examples.py` dùng chung trình chạy này.

Khi thêm tiền tố mới, bổ sung vào `TOPICS` trong `scripts/catalog.py` rồi chạy `make catalog`. CI kiểm tra tên script và danh mục.

| Lệnh | Đầu vào và kết quả |
| --- | --- |
| `make check` | Ruff và bộ test mặc định. Không cần kho audit. |
| `make dataset` | Đóng gói các file đã xác minh theo [manifest v1](../datasets/README.md). |
| `make regression-isolated` | Dùng ZIP đã xác minh trong thư mục tạm. |
| `make regression` | Bật `VIEWSCULPT_BENCH=1`, cần ảnh và mesh đã lưu trong `audit/` và `output/results/`. |
| `python scripts/restore_targets.py` | Khôi phục tám mesh chuẩn còn thiếu cho caps, fillet và partition nếu đã có đủ ảnh gốc. |

## Tạo báo cáo và viewer

Cần macOS và mô hình MoGe đã cấu hình. Các lệnh sau ghi vào `output/`. Sao lưu kết quả cần giữ trước khi chạy lại.

```sh
make workspace
source env.sh
make wheel
python benchmarks/launch.py run
python benchmarks/launch.py frozen
python benchmarks/launch.py report
python benchmarks/launch.py examples
python examples/viewer/pack.py
```

`run.py` gọi `fixtures.py`, `holdout.py`, `unseen.py` và `evaluate.py` cho năm mẫu. Mesh rái cá nằm ở `examples/assets/single-view/sculpt.glb`. `frozen.py` ghi hash của wheel trong `dist/` và chạy bằng môi trường Python hiện tại. Để đo chính wheel, cài nó trong môi trường riêng trước khi chạy. `examples.py` tạo hai mẫu màu và nhân vật từ `examples/assets/` cho viewer.

Mở `output/exports/viewer.html` trong trình duyệt. Repo có sẵn Three.js bundle và giấy phép trong `examples/viewer/`. Khi sửa `examples/viewer/app.js`, chạy `esbuild examples/viewer/app.js --bundle --minify --outfile=examples/viewer/bundle.js` với Three.js đã cài rồi đóng gói HTML lại.

Đọc output/reports/report.md, output/reports/measurements.csv và output/reports/comparison.png. Hình tại 37° chỉ dùng để đánh giá và xem xét kết quả. Đã có điều chỉnh thuật toán sau khi xem các mẫu. Các phép kiểm là hồi quy trên bộ phát triển. Ảnh đồ họa có viền đậm, đuôi, phần bị che, mặt sau và độ dày tuyệt đối vẫn có thể sai. GLB chưa rig, chưa retopology và chưa bảo đảm phù hợp in 3D.
