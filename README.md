# ViewSculpt

Mỗi lần chạy, người dùng chọn **một** công cụ tạo model. Sau khi công cụ đó xuất xong GLB, trình chạy `./generate` tự gọi ViewSculpt trong tiến trình riêng và lưu báo cáo cạnh GLB. ViewSculpt chỉ đọc file cuối và dữ liệu đối chiếu. Điểm thấp không kích hoạt sửa mesh, đổi seed hay chạy công cụ khác.

## Cài trên Mac Apple Silicon

Dùng Python 3.12 và uv. Để đối chiếu hình ảnh cần Swift và Metal. Cài riêng công cụ đã chọn theo một trong ba mục dưới đây.

```sh
uv venv --python 3.12
source env.sh
uv pip install -e .
```

Các bộ cài lưu dữ liệu trong `.runtime/` tại gốc repo. Git bỏ qua thư mục này. `.runtime/models/2mv/` chứa môi trường Python riêng và trọng số. `.runtime/providers/` chứa `sculta/`, `img2threejs/` và `three-export/` tùy công cụ đã cài. Có thể đặt `VIEWSCULPT_2MV_DIR` hoặc `VIEWSCULPT_PROVIDERS_DIR` trước khi cài để đổi nơi lưu. Chỉ chấm GLB bằng ViewSculpt thì không cần cài các công cụ tạo model.

### Hunyuan3D-2mv

```sh
bash scripts/install_2mv.sh
./generate 2mv tests/fixtures/seal output/2mv/seal.glb --device mps --steps 12 --resolution 128 --chunks 4096
```

Cung cấp bốn ảnh RGBA tách nền cùng vật thể, tên theo **vị trí camera**. Bộ chạy chuyển tên trái và phải sang quy ước của [Tencent](https://huggingface.co/tencent/Hunyuan3D-2mv). Ảnh top chỉ dùng để chấm. Ví dụ giảm tải trên M4 16 GB. Mặc định là 30 bước, độ phân giải 380 và 20.000 phần tử mỗi chunk. Bản Mac dùng MPS và MLX cho attention với trọng số FP16, tắt fallback MPS. Bộ cài Mac lưu model ở `.runtime/models/2mv`. Nhánh CUDA cần tự chuẩn bị môi trường Tencent tương ứng.

### Sculta

```sh
bash scripts/install_geometry.sh sculta
./generate sculta tests/fixtures/seal integrations/sculta/seal.sculta output/sculta/seal.glb
```

Cần Node.js và npm. Với vật thể mới, agent phân tích ảnh và viết Sculta-Pipe theo [hướng dẫn Sculta](https://github.com/wrong-nebula/sculta) đã cài tại `$VIEWSCULPT_PROVIDERS_DIR/sculta/SKILL.md`. Dùng kiểm tra và critique của Sculta trong lúc dựng. Chỉ truyền script cuối cho lệnh trên. Script mẫu mô tả riêng vật thể seal.

### img2threejs

Cần Node.js, npm và Google Chrome cho bước chuyển factory Three.js thành GLB. Dùng [quy trình agent của img2threejs](https://github.com/img2threejs/img2threejs/blob/fe2b55080d5413cfd7adfa46168e8afca69e493a/SKILL.md) với profile local `procedural-generic`.

```sh
bash scripts/install_geometry.sh img2threejs
repo="$PWD"
forge="$repo/integrations/img2threejs/forge.sh"
mkdir -p "$repo/output/img2threejs/seal"
cd "$repo/output/img2threejs/seal"
cat "$("$forge")/SKILL.md"
"$forge" state.py init --state .img2threejs/state.json --reference "$repo/tests/fixtures/seal/front.png" --profile procedural-generic --spec seal.json
"$forge" next.py --state .img2threejs/state.json
```

Agent thực hiện từng bước theo `next.py`, từ phân tích ảnh, spec, vật liệu, sinh factory đến kiểm duyệt đa góc. Ghi bằng chứng bằng `state.py mark`. Chỉ chạy lệnh xuất sau khi agent duyệt factory cuối. Ví dụ với hàm `createSealModel` trả về Three.js Object3D trong file TypeScript đã tạo.

```sh
"$repo/generate" img2threejs "$repo/tests/fixtures/seal" src/createObjectModel.ts createSealModel "$repo/output/img2threejs/seal.glb"
cd "$repo"
```

Chạy từ thư mục chứa các texture mà factory tham chiếu bằng URL tương đối. Chỉ dùng mã tin cậy. Bộ xuất dùng GLTFExporter cho cảnh tĩnh, không tải tài nguyên mạng. Giữ file TS gốc cho logic tương tác hoặc shader tùy chỉnh. Tích hợp này không gọi dịch vụ Tripo. Hai quy trình agent cần bước soạn nguồn trước khi xuất và không tự tạo mã từ thư mục ảnh.

## Xem GLB

Mở [viewer/index.html](viewer/index.html) trực tiếp bằng Chrome, chọn **Mở GLB** hoặc thả file vào cửa sổ. Có thể thử ngay với [mẫu rái cá](tests/fixtures/otter/source.glb). Viewer chạy offline và chỉ căn đối tượng trong cảnh xem. ViewSculpt chấm GLB trong hệ tọa độ gốc.

Để tạo một trang HTML kèm model, chạy lệnh sau từ gốc repo với một hoặc nhiều GLB có tên file khác nhau.

```sh
python viewer/pack.py tests/fixtures/otter/source.glb -o output/benchmarks/otter.html
```

## Chấm lại một file đã có

```sh
viewsculpt evaluate output/sculta/seal.glb --images tests/fixtures/seal -o output/sculta/recheck.json
viewsculpt evaluate output/sculta/seal.glb
```

Lệnh đầu chấm theo ảnh, lệnh sau chỉ thống kê hình học. Có thể thêm `--reference truth.glb` để so sánh ở góc 37°. Dùng tên GLB mới mỗi lần tạo. Báo cáo tự động có hậu tố `.viewsculpt.json`. Nếu chấm lỗi, trình chạy trả mã 3 và giữ GLB. Dùng lại lệnh chấm với đường dẫn JSON mới.

## Cấu trúc repo

| Đường dẫn | Vai trò |
| --- | --- |
| `generate` | Chạy một công cụ rồi gọi trình đánh giá. |
| `integrations/` | Các lệnh tạo hoặc xuất GLB của từng công cụ. |
| `src/viewsculpt/` | CLI và API đọc GLB, render Metal và tính điểm. |
| `viewer/` | Trình xem GLB chạy offline trong trình duyệt. |
| `scripts/` | Cài đặt, đóng gói và kiểm tra bộ dữ liệu. |
| `tests/` | Kiểm thử và dữ liệu mẫu trong `tests/fixtures/`. |
| `benchmarks/` | Nghiên cứu, bộ sinh mẫu và manifest hồi quy trong `benchmarks/datasets/`. |
| `output/` | Kết quả do người dùng tạo trong `2mv/`, `sculta/`, `img2threejs/`. Báo cáo nghiên cứu nằm ở `benchmarks/`. |
| `.runtime/` | Trọng số, công cụ, cache và dữ liệu kiểm thử cục bộ. |
| `.venv/`, `build/`, `dist/` | Môi trường Python, file build tạm và wheel phát hành. |
| `.github/workflows/` | Kiểm tra tự động trên macOS. |

`make workspace` tạo các thư mục đầu ra và liên kết `audit` đến `.runtime/audit/` cho các thử nghiệm cũ. Các lệnh tạo và chấm GLB không cần liên kết này.

Xem [luồng và cách tính điểm](ARCHITECHTURE.md) và [kiểm thử](benchmarks/README.md). Để phát triển, cài thêm `uv pip install -e '.[dev,surface,bench]'` rồi chạy `make check`. Wheel cung cấp CLI và API Python để đánh giá. Trình chạy và các tích hợp nằm trong repo. Lệnh cũ `viewsculpt build` và API `reconstruct` đã được rút khỏi giao diện sản phẩm.
