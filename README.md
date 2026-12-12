# ViewSculpt

Thư viện Python tạo mesh tĩnh GLB từ ảnh một vật thể hoặc vài góc nhìn trực giao. Gói hỗ trợ ảnh RGB nền đều, PNG trong suốt, mask riêng, ảnh clay và màu đỉnh. Đã thử trên Mac mini M4. Thư viện không yêu cầu Blender. Có thể tạo trình xem Three.js ngoại tuyến từ kết quả benchmark.

## Dùng trong project này

Chạy từ thư mục gốc của repo. Khi clone hoặc chuyển project sang đường dẫn mới, tạo môi trường riêng bằng Python 3.12 để CLI và pytest dùng đúng mã nguồn.

```sh
uv venv --python 3.12
source env.sh
uv pip install -e '.[surface,dev]'
viewsculpt build examples/assets/knight/input.webp --cpu --size 192 -o output/exports/knight.glb
```

Lệnh trên tạo `output/exports/knight.glb` và báo cáo `knight.json` bằng CPU. Chạy `viewsculpt build --help` để xem các tùy chọn.

## Tài liệu

- [Kiến trúc Image to 3D và sơ đồ xử lý](ARCHITECHTURE.md)
- [Dựng hình nhiều góc, căn chỉnh, Sweep, Clay và màu](docs/reconstruction.md)
- [Benchmark và viewer](benchmarks/README.md) · [Danh mục theo chủ đề và đợt nghiên cứu](benchmarks/CATALOG.md)
- [Bộ hồi quy độc lập và môi trường tái lập](datasets/README.md)
- [Lịch sử thử nghiệm và các giới hạn đã phát hiện](docs/history.md)

## Cài ở nơi khác

Từ thư mục mã nguồn, dùng Python 3.12 và pip.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
export VIEWSCULPT_MODEL="/path/to/moge2-vitl-normal-mixed.mlpackage"
viewsculpt build front.png --size 320 --tiles 2 --steps 6 -o object.glb
```

Đặt VIEWSCULPT_MODEL tới thư mục .mlpackage đã giải nén. Adapter dùng Swift, Core ML trên macOS 15+, hàm square, đầu vào RGB 840 × 840 và các đầu ra normal, points, mask 960 × 960 kiểu Float32 của bản MoGe-2 đã thử. Wheel chứa mã Swift. Trọng số mô hình nằm riêng. Mỗi lần dự đoán chạy cục bộ. Cache trong ~/.cache/viewsculpt chứa runner và bản đồ suy ra từ ảnh. Lần chạy đầu biên dịch Swift và JIT rasterizer. Tuỳ chọn --cpu bỏ qua mô hình. Nếu không cấu hình model thì chế độ mặc định cũng dùng CPU hình học. Kiểm tra normal_views và depth_views trong JSON đầu ra trước khi so với benchmark AI.

## Python

```python
from viewsculpt import reconstruct, Mesh
from viewsculpt.metrics import score

r = reconstruct("front.png", size=320, steps=5)
r.save("object.glb")
print(r.report["selected_step"])

views = {"front": "front.png", "left": "left.png", "back": "back.png"}
multi = reconstruct(views, aligned=True, size=256, color=True, detail=0.35)
multi.save("object-color.glb")

# Nếu có mesh chuẩn đặt cùng hệ tọa độ
a = Mesh.load("truth.glb").render(37, 256)
b = Mesh.load("object-color.glb").render(37, 256)
print(score(a, b))
```

- Ảnh có thể là đường dẫn, PIL.Image hoặc mảng uint8. masks nhận mask một ảnh hoặc dict theo góc, pixel dương là vật thể. Tách từng góc của sheet thành ảnh riêng trước khi truyền. Dùng mask riêng nếu bóng đổ, nền phức tạp hoặc vật thể gần màu nền.
- Mặt trước nhìn từ +Z, trục +Y hướng lên. left nhìn từ −X, mũi hướng sang phải trên ảnh nghiêng, right nhìn từ +X. back nhìn từ −Z. top nhìn từ +Y với +Z hướng xuống ảnh. bottom nhìn từ −Y. Các ảnh không được lật tùy ý.
- aligned=True giữ nguyên khung vuông theo cùng tỷ lệ và tâm. Bắt buộc nếu có top hoặc bottom. Chế độ mặc định căn tâm từng vật thể và chuẩn hoá chiều cao. Kích thước khung toàn ảnh bằng 2 đơn vị GLB. Không có đơn vị mét nếu thiếu thông tin tỷ lệ.
- size từ 48 đến 512. Bắt đầu 192–256 trên máy 16 GB, tăng 320 để giữ chi tiết. Bộ nhớ lưới voxel tăng theo lũy thừa ba. tiles=2 bổ sung tối đa bốn crop khi chạy MoGe. steps là số vòng tối đa. Thư viện chọn trạng thái có hàm lỗi thấp nhất trên đầu vào.
- detail điều chỉnh đóng góp của ánh sáng. Với ảnh vẽ, thử 0.15–0.35 và color=True. Với clay, dùng 1. Màu đỉnh có thể giữ cả bóng đổ. Vùng không nhìn thấy nhận màu đỉnh gần nhất. thickness điều chỉnh độ dày giả định khi thiếu mặt bên. carve=0 để xem khối khởi đầu từ silhouette khi steps=0.
- Có thể truyền list View được tạo bởi prepare, gắn normal dạng H × W × 3 theo camera X phải, Y lên, Z về người xem và depth dạng H × W tăng về phía camera. Độ sâu là gợi ý tương đối theo pixel, có thể được căn lại theo silhouette. Đặt model=None để dùng các bản đồ cấp sẵn.
- Đầu ra gồm GLB và JSON ghi thông số, số tam giác, lịch sử hàm lỗi và IoU. Lệnh compare cần hai GLB cùng tỷ lệ, tâm và góc, không tự căn ICP.

## Cách dựng

1. Tách mask và xác định hệ trục từng camera. Chế độ Core ML dự đoán độ sâu và normal, có thể trộn normal từ các crop cục bộ.
2. Tích phân độ dốc bằng hệ Poisson có ràng buộc chiều sâu. Với vật thể tròn đối xứng hoặc tấm phù điêu mờ gần phẳng, dùng thêm mô hình ánh sáng khuếch tán. Các điều kiện kích hoạt dựa trên mask và dự đoán, không dùng tên asset.
3. Giao các trường khoảng cách silhouette trong thể tích, điều chỉnh mặt trước và sau, trích xuất bằng marching cubes. Mặt bên và trên kiểm soát thể tích và bước chỉnh đỉnh.
4. Render CPU có z-buffer. Tối ưu đỉnh nhìn thấy bằng sai số normal, biên và độ sáng. Hạn chế tam giác đảo hướng và giữ trạng thái có lỗi đầu vào thấp nhất. Tô màu sau cùng nếu được yêu cầu.

## Cấu trúc project

| Thư mục | Công việc |
| --- | --- |
| [src/viewsculpt](src/viewsculpt/) | Thư viện và CLI. Xem [sơ đồ pipeline](ARCHITECHTURE.md). |
| [tests](tests/) | `unit/` kiểm tra từng thuật toán, `integration/` kiểm tra tương tác giữa các thành phần, `regression/` chứa các bộ test dùng mẫu đã lưu cùng các ca kiểm soát liên quan. |
| [benchmarks](benchmarks/README.md) | Quy trình chuẩn ở `core/`, mẫu ở `fixtures/`, phép đo ở `evaluation/`, thử nghiệm theo chủ đề ở `experiments/`. |
| [examples](examples/) | Ảnh và mesh mẫu trong `assets/`, trình xem Three.js trong `viewer/`. |
| [scripts](scripts/), [datasets](datasets/README.md) | Quản lý môi trường, kiểm tra wheel, danh mục và dữ liệu hồi quy. |
| [docs](docs/) | Hướng dẫn dựng hình và lịch sử thử nghiệm. |
| `output/` | Mesh và ảnh benchmark trong `results/`, báo cáo trong `reports/`, demo và HTML trong `exports/`. |
| `dist/` | Wheel cài đặt. |
| `../viewsculpt-data/` | Dữ liệu nghiên cứu cục bộ cùng cấp với repo. Nằm ngoài Git. |

### Chuẩn bị máy nghiên cứu

Sau khi tạo môi trường Python, chạy `make workspace` từ gốc repo trước khi dùng dữ liệu local. Lệnh tạo các thư mục cần thiết và liên kết tương thích. Nếu gặp đường dẫn cũ đã có dữ liệu, lệnh dừng và giữ nguyên dữ liệu đó. Chỉ dùng thư viện hoặc chạy test với ZIP riêng thì có thể bỏ qua bước này.

```text
Projects/
├── viewsculpt/
│   ├── output/{results,reports,exports}/
│   └── dist/
└── viewsculpt-data/
    ├── audit/          # Ảnh, mesh, kết quả nghiên cứu theo đợt
    ├── regression/     # regression-v1.zip
    ├── models/         # MoGe .mlpackage hoặc liên kết tới model có sẵn
    └── archive/        # Bản lưu do người dùng chọn
```

`audit` trỏ tới `../viewsculpt-data/audit`, `results` trỏ tới `output/results`. Thay đổi file qua các liên kết cũng thay đổi file gốc. Khi chuyển máy, sao lưu thư mục dữ liệu riêng. `make workspace` chỉ tạo cấu trúc, không tải dữ liệu. [Hướng dẫn bộ hồi quy](datasets/README.md) mô tả cách mang theo ZIP.

`assets` và `viewer` là liên kết tới `examples/`. Các lệnh benchmark chính trong `bench/` vẫn dùng được. Với thử nghiệm lịch sử, chạy `python benchmarks/launch.py TÊN_SCRIPT` từ gốc repo để nạp đúng đường dẫn import.

## Kiểm tra

Sau khi cài nhóm `surface,dev`, chạy `make check` để kiểm tra lint, format và test mặc định. Dùng `make wheel` để đóng gói. Make dùng `.venv/bin/python` theo mặc định, có thể đặt `PYTHON` để đổi môi trường.

Để chạy đủ các test có thư viện tùy chọn, cài thêm nhóm `bench` theo [hướng dẫn môi trường](datasets/README.md). `make regression-isolated` chạy toàn bộ test với bộ ZIP riêng.

[GitHub Actions](.github/workflows/ci.yml) chạy kiểm tra mặc định, build wheel rồi thử CLI CPU trong môi trường riêng trên macOS khi push hoặc mở pull request. Bộ ZIP hồi quy nằm ngoài CI mặc định.

## Ví dụ sau khi tạo benchmark

```sh
source env.sh
viewsculpt build output/results/panel/front.png --aligned --size 192 -o output/exports/model.glb
viewsculpt build output/results/otter/front.png --left output/results/otter/left.png --back output/results/otter/back.png --aligned --size 192 -o output/exports/otter.glb
viewsculpt compare output/results/otter/truth.glb output/exports/otter.glb --angles front left back 37 --size 192
```
