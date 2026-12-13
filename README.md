# ViewSculpt

Mỗi lần chạy, người dùng chọn **một** công cụ tạo model. Sau khi công cụ đó xuất xong GLB, trình chạy `./generate` tự gọi ViewSculpt trong tiến trình riêng và lưu báo cáo cạnh GLB. Bộ đánh giá ViewSculpt chỉ đọc file cuối và dữ liệu đối chiếu. Điểm thấp không kích hoạt sửa mesh hay chạy công cụ khác.

## Cài trên Mac Apple Silicon

Dùng Python 3.12 và uv. Để đối chiếu hình ảnh cần Swift và Metal. Nếu chỉ chấm GLB, bỏ qua hai lệnh cuối. Để cài bộ dựng hình cần Node.js 24, npm, curl và tar. Cài Blender riêng hoặc đặt `BLENDER_BIN` trỏ tới file thực thi. Trình xuất Three.js trong repo dùng Chrome.

```sh
uv venv --python 3.12
source env.sh
uv pip install -e .
viewsculpt install
viewsculpt status --json
```

## Quản lý bản cài

Wheel ViewSculpt chứa bộ đánh giá, trình quản lý, công cụ tích hợp, Blender Skill và [manifest phiên bản](src/viewsculpt/release/manifest.json). Mỗi lần phát hành dùng một số phiên bản mới. Hai tệp lock cùng thư mục khóa phiên bản và mã kiểm tra các gói npm. ViewSculpt tải các gói và skill còn lại trong lúc cài. Việc kiểm tra trạng thái chạy offline.

| Lệnh | Tác dụng |
| --- | --- |
| `viewsculpt install` | Cài lần đầu. Giữ nguyên bản đã có. |
| `viewsculpt status --json` | Xem phiên bản đã cài, phiên bản wheel đang chạy và trạng thái từng thành phần. |
| `viewsculpt update` | Cài bản mới hơn từ wheel đang chạy. Nếu chưa có bản cài thì khởi tạo. |
| `viewsculpt repair` | Tạo lại bộ công cụ từ wheel đang chạy, kể cả khi cùng phiên bản. |
| `viewsculpt uninstall` | Gỡ bộ công cụ đang quản lý. Giữ Blender, môi trường Python, dữ liệu dự án và các bản cài thủ công. |

Mặc định dùng `~/.local/share/viewsculpt`. Có thể đặt `VIEWSCULPT_HOME` hoặc truyền `--home PATH` sau tên lệnh. Để gọi `./generate` với cùng bản cài, đặt `VIEWSCULPT_HOME` tương ứng. `VIEWSCULPT_PROVIDERS_DIR` chỉ định thư mục provider thủ công và được ưu tiên khi xuất. Khi chưa có bản quản lý, repo vẫn đọc được `.runtime/providers` cũ.

**Cập nhật độc lập.** Thay wheel bằng bản phát hành tin cậy mới hơn trong môi trường Python rồi chạy `viewsculpt update`. Ví dụ với một wheel đã xác minh, dùng `uv pip install --upgrade /path/to/viewsculpt-X.Y.Z-py3-none-any.whl`. Phiên bản khả dụng lấy từ wheel được cung cấp. CLI không tìm phiên bản mới trên mạng. Nếu tải, xác minh hoặc chạy thử công cụ thất bại trước khi kích hoạt, liên kết `current` tiếp tục trỏ tới bản cũ. Khi dùng CLI độc lập, việc thay wheel Python do trình cài Python quản lý riêng.

**Ứng dụng tích hợp.** Xác minh SHA-256 từ nguồn tin cậy trước khi giải nén wheel vào thư mục tạm riêng. Gọi `python -I -S /path/to/viewsculpt/manager.py status --home PATH --json` hoặc thay `status` bằng thao tác trong bảng. Dùng cùng thư mục cho các thao tác. Kết quả JSON schema 1 có `ok`, `installed`, `ready`, `version`, `availableVersion`, `updateAvailable` và `components`. Lỗi thao tác trả mã khác 0 cùng `ok=false` và `error`. Thiếu Blender có thể khiến `ready=false` dù cài thành công. Trạng thái này kiểm tra tệp, phiên bản và công cụ hệ thống. Ứng dụng vẫn cần kiểm tra sandbox, quyền chạy và khả năng import thư viện Python của mình.

## Chuẩn bị đầu vào

Agent hoặc artist đọc ảnh và tạo nguồn cho công cụ đã chọn. `./generate` nhận nguồn đã duyệt, xuất GLB rồi gọi ViewSculpt. Lệnh này không tự viết script từ thư mục ảnh.

Các lệnh dưới đây chạy từ gốc repo. Thay `work/images` và các file trong `work/` bằng đường dẫn của bạn. Cần ít nhất một ảnh PNG vuông, tên theo vị trí camera `front`, `left`, `back`, `right`, `top` hoặc `bottom`. Các ảnh phải cùng kích thước 16–2048 px, cùng khung trực giao, nền trong suốt hoặc đồng nhất. Cần đủ bốn góc ngang để có kết luận đạt hay không đạt về đường bao.

Trước khi xuất, trình chạy kiểm tra ảnh, nguồn, GLB tham chiếu nếu có, các chương trình cần thiết và đường dẫn đầu ra. Cả `model.glb` và `model.viewsculpt.json` phải là tên mới. Một script vẫn có thể lỗi khi thực thi. Chỉ chạy mã nguồn tin cậy.

### Sculta

```sh
./generate sculta work/images work/model.sculta output/sculta/model.glb
```

Cần Node.js và npm. Với vật thể mới, agent phân tích ảnh và viết Sculta-Pipe theo [hướng dẫn Sculta](https://github.com/wrong-nebula/sculta) đã cài tại `current/providers/sculta/SKILL.md` trong thư mục quản lý. Dùng kiểm tra và critique của Sculta trong lúc dựng. Chỉ truyền script cuối cho lệnh trên.

### img2threejs

Cần Node.js, npm và Google Chrome cho bước chuyển factory Three.js thành GLB. Dùng [quy trình agent của img2threejs](https://github.com/img2threejs/img2threejs/blob/fe2b55080d5413cfd7adfa46168e8afca69e493a/SKILL.md) với profile local `procedural-generic`.

```sh
repo="$PWD"
forge="$repo/integrations/img2threejs/forge.sh"
mkdir -p "$repo/output/img2threejs/model"
cd "$repo/output/img2threejs/model"
cat "$("$forge")/SKILL.md"
"$forge" state.py init --state .img2threejs/state.json --reference "$repo/work/images/front.png" --profile procedural-generic --spec model.json
"$forge" next.py --state .img2threejs/state.json
```

Agent thực hiện từng bước theo `next.py`, từ phân tích ảnh, spec, vật liệu, sinh factory đến kiểm duyệt đa góc. Ghi bằng chứng bằng `state.py mark`. Chỉ chạy lệnh xuất sau khi agent duyệt factory cuối. Ví dụ với hàm `createModel` trả về Three.js Object3D trong file TypeScript đã tạo.

```sh
"$repo/generate" img2threejs "$repo/work/images" src/createObjectModel.ts createModel "$repo/output/img2threejs/model.glb"
cd "$repo"
```

Chạy từ thư mục chứa các texture mà factory tham chiếu bằng URL tương đối. Chỉ dùng mã tin cậy. Bộ xuất dùng GLTFExporter cho cảnh tĩnh, không tải tài nguyên mạng. Giữ file TS gốc cho logic tương tác hoặc shader tùy chỉnh. Tích hợp này không gọi dịch vụ Tripo. Hai quy trình agent cần bước soạn nguồn trước khi xuất và không tự tạo mã từ thư mục ảnh.

### Blender Agent

Khi dựng từ ảnh, dùng skill [`$blender-image-to-3d`](.agents/skills/blender-image-to-3d/SKILL.md) của repo theo phương án C. Xem [lệnh dựng và duyệt trong Blender](integrations/blender/README.md). Agent xem các ảnh, viết script Python, dựng scene và xem các bản render bằng Cycles Metal trước khi chọn file `.blend`. Nếu đã có scene được duyệt, xuất trực tiếp bằng lệnh sau.

```sh
./generate blender work/images work/scene.blend output/blender/model.glb
```

Cần cài Blender riêng. Lệnh trên xuất scene đã lưu rồi chấm GLB, không tự gọi dịch vụ AI hoặc thay đổi scene đang mở.

## Xem GLB

Mở [viewer/index.html](viewer/index.html) trực tiếp bằng Chrome, chọn **Mở GLB** hoặc thả file vào cửa sổ. Viewer chạy offline và chỉ căn đối tượng trong cảnh xem. ViewSculpt chấm GLB trong hệ tọa độ gốc.

Để tạo một trang HTML kèm model, chạy lệnh sau từ gốc repo với một hoặc nhiều GLB có tên file khác nhau.

```sh
python viewer/pack.py output/sculta/model.glb -o output/viewer/model.html
```

## Chấm lại một file đã có

```sh
viewsculpt evaluate output/sculta/model.glb --images work/images -o output/sculta/recheck.json
viewsculpt evaluate output/sculta/model.glb
```

Lệnh đầu chấm theo ảnh, lệnh sau chỉ thống kê hình học. Có thể thêm `--reference truth.glb` để so sánh ở góc 37°. Dùng tên GLB mới mỗi lần tạo. Báo cáo tự động có hậu tố `.viewsculpt.json`. Nếu chấm lỗi, trình chạy trả mã 3 và giữ GLB. Dùng lại lệnh chấm với đường dẫn JSON mới.

## Cấu trúc repo

| Đường dẫn | Vai trò |
| --- | --- |
| `generate` | Chạy một công cụ rồi gọi trình đánh giá. |
| `integrations/` | Các lệnh tạo hoặc xuất GLB của từng công cụ. |
| `src/viewsculpt/` | CLI và API đọc GLB, render Metal và tính điểm. |
| `viewer/` | Trình xem GLB chạy offline trong trình duyệt. |
| `scripts/` | Cài công cụ tạo hình và kiểm tra wheel. |
| `tests/` | Test tự tạo dữ liệu trong thư mục tạm. |
| `output/` | Kết quả do người dùng tạo trong `sculta/`, `img2threejs/`, `blender/` và `viewer/`. |
| `.runtime/` | Công cụ cài cục bộ và cache. |
| `.venv/`, `build/`, `dist/` | Môi trường Python, file build tạm và wheel phát hành. |
| `.github/workflows/` | Kiểm tra tự động trên macOS. |

## Phát triển

```sh
uv pip install -e '.[dev]'
make check
make test-metal
make test-exporters
make wheel
```

`make check` chạy lint và test không cần GPU. `make test-metal` chạy đối chiếu ảnh và GLB trên máy Mac có Swift và Metal. `make test-exporters` dùng cả ba công cụ đã cài, Chrome và Blender với Cycles Metal. Bộ test tạo nguồn đơn giản và chạy từng công cụ riêng. Wheel trong `dist/` cung cấp CLI quản lý, API đánh giá và tài nguyên tích hợp. Trình chạy `./generate` và [viewer](viewer/README.md) nằm trong repo. Xem [luồng và cách tính điểm](ARCHITECTURE.md).
