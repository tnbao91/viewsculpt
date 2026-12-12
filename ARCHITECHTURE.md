# ViewSculpt · Từ ảnh 2D đến mesh 3D

ViewSculpt dựng mesh tĩnh từ ảnh trực giao của cùng một vật thể. Đường bao giới hạn thể tích có thể có của vật thể. Bản đồ độ sâu và pháp tuyến, nếu có, giúp ước lượng hình dạng bên trong giới hạn đó. Thư viện render mesh về các góc đầu vào để đo sai lệch và chọn hình học phù hợp.

**Điểm cần chú ý khi đánh giá** là nhiều hình khối khác nhau có thể cho cùng một tập ảnh. Một chiếc cốc có thể khớp đường bao ở cả năm góc nhưng vẫn sai độ sâu lòng cốc.

## 1. Luồng tổng thể

```mermaid
flowchart TD
    A["1–6 ảnh trực giao hoặc danh sách View"] --> B["Chuẩn bị ảnh, mask và hệ trục"]
    B --> C{"Nguồn thông tin bề mặt"}
    C -->|CPU| D["Đường bao và giả định hình học"]
    C -->|MoGe-2| E["Dự đoán độ sâu và pháp tuyến"]
    C -->|View có sẵn| F["Dùng bản đồ do ứng dụng cung cấp"]
    D --> G["Chọn phương pháp dựng hình"]
    E --> G
    F --> G
    G --> H["Dựng và tinh chỉnh mesh theo từng chế độ"]
    H --> I["Hiệu chỉnh hình học nếu đủ bằng chứng"]
    I --> J["Tô màu đỉnh nếu được yêu cầu"]
    J --> K["Result gồm Mesh và báo cáo"]
    K -->|save| L["GLB và JSON"]
    L -.-> M["Benchmark riêng nếu có dữ liệu chuẩn"]
```

[API Python](src/viewsculpt/__init__.py) và [CLI](src/viewsculpt/cli.py) cùng gọi [reconstruct](src/viewsculpt/pipeline.py). Python trả về `Result` trong bộ nhớ. Lệnh `viewsculpt build` gọi `Result.save()` để ghi hai file cùng tên gốc.

## 2. Hệ camera và năm góc đầu vào

Mỗi ảnh biểu diễn một phép chiếu trực giao. Nhãn hướng cho biết vị trí camera so với tâm vật thể. Trục Y hướng lên, mặt trước hướng về +Z.

```mermaid
flowchart LR
    F["Front · +Z"] --> XY["Chiều rộng X và chiều cao Y"]
    B["Back · −Z"] --> XY
    L["Left · −X"] --> ZY["Chiều sâu Z và chiều cao Y"]
    R["Right · +X"] --> ZY
    T["Top · +Y"] --> XZ["Chiều rộng X và chiều sâu Z"]
    U["Bottom · −Y, tùy chọn"] -.-> XZ
    XY --> V["Cùng hệ tọa độ 3D"]
    ZY --> V
    XZ --> V
```

- **Một ảnh** cần mặt trước. Hình dạng mặt sau và độ dày phụ thuộc nhiều vào giả định của thuật toán.
- **Năm ảnh** gồm front, back, left, right và top. Giữ cùng tâm, tỷ lệ và khung vuông. Khi nhìn từ trên, phía +Z nằm ở mép dưới ảnh.
- **Căn chỉnh** dùng `aligned=True` nếu ảnh đã khớp. `auto_align=True` xử lý dịch chuyển nhỏ giữa các khung cùng tỷ lệ. `subpixel=True` hỗ trợ dịch chuyển dưới một pixel trên ảnh RGBA phù hợp. Các bước này không sửa phối cảnh hay thay đổi tiêu cự.
- **Tỷ lệ** của khung ảnh tương ứng 2 đơn vị trong GLB. Muốn quy đổi sang kích thước vật lý cần một số đo tham chiếu.

## 3. Từ ảnh đến dữ liệu mỗi góc

```mermaid
flowchart TD
    A["Ảnh RGB hoặc RGBA"] --> B["Tách vật thể bằng alpha, mask riêng hoặc nền đều"]
    B --> C["Chuẩn hóa và căn khung"]
    C --> D["RGB và mask theo camera"]
    D --> E["Giữ màu nguồn để tô đỉnh"]
    D --> F["Tách màu sơn nếu bật trên Clay"]
    F --> G{"Cần dự đoán bằng MoGe-2?"}
    G -->|Có| H["Core ML tạo depth và normal"]
    G -->|Không| I["Giữ bản đồ có sẵn hoặc để trống"]
    H --> J["Kiểm tra kích thước và giá trị hữu hạn"]
    I --> J
    J --> K["Các View dùng để dựng hình"]
```

| Dữ liệu | Vai trò |
| --- | --- |
| `mask` | Xác định pixel thuộc vật thể, kể cả khoảng trống nhìn xuyên qua. |
| `rgb` | Cung cấp màu và tín hiệu sáng tối cho các thuật toán phù hợp. |
| `depth` | Độ sâu tương đối, giá trị tăng về phía camera. |
| `normal` | Hướng pháp tuyến bề mặt trong hệ camera, giúp ước lượng độ nghiêng. |

Với `model="auto"`, thư viện đọc `VIEWSCULPT_MODEL`. Nếu chưa cấu hình, thư viện dùng CPU. `model=None` hoặc `--cpu` tắt dự đoán. Python vẫn dùng được các bản đồ đã gắn trên `View`. Adapter [Core ML](src/viewsculpt/inference/coreml.py) chạy MoGe-2 cục bộ trên macOS với trọng số cài riêng.

## 4. Từ đường bao đến thể tích và mesh

Sơ đồ này mô tả nhánh dựng thể tích cơ bản trong [volume.py](src/viewsculpt/geometry/volume.py). Một số chế độ dùng phương pháp dựng riêng ở mục 5.

```mermaid
flowchart TD
    A["Mask trước và sau"] --> X["Kéo dài dọc trục Z"]
    B["Mask trái và phải"] --> Y["Kéo dài dọc trục X"]
    C["Mask trên và dưới nếu có"] --> Z["Kéo dài dọc trục Y"]
    X --> D["Lấy giao các thể tích hiện có"]
    Y --> D
    Z --> D
    D --> E["Khối bao theo đường nhìn · Visual hull"]
    F["Depth và normal nếu có"] --> G["Ước lượng bề mặt và tích phân độ dốc"]
    E --> H["Giới hạn bề mặt theo đường bao các góc khác"]
    G --> H
    H --> I["Làm mượt trường thể tích và đóng biên"]
    I --> J["Marching Cubes tại mức 0"]
    J --> K["Danh sách đỉnh và tam giác"]
```

**Ví dụ với chiếc cốc có quai**

1. Ảnh trước cho biết hình dáng thân cốc và khoảng trống trong quai nếu nhìn xuyên được.
2. Ảnh bên giới hạn độ dày. Ảnh trên giúp định vị miệng cốc và quai.
3. Giao các đường bao tạo khối thô. Một hốc kín đáy vẫn có thể bị lấp vì mọi tia nhìn qua miệng cốc đều chạm vật thể.
4. Độ sâu, pháp tuyến và ánh sáng có thể cung cấp thêm dấu hiệu về lòng cốc. Nếu thiếu bằng chứng, cần kiểm tra mặt cắt hoặc bổ sung số đo. Với hốc trụ phù hợp, Clay nhận `cavity_fraction` bằng độ sâu từ miệng đến đáy lòng chia cho chiều cao vật thể.

## 5. Chọn chế độ fusion

```mermaid
flowchart TD
    A["Tham số fusion"] --> B["classic"]
    A --> C["standard · mặc định"]
    A --> D["support"]
    A --> E["clay"]
    A --> F["sweep"]
    B --> G["Dựng thể tích cơ bản"]
    C --> H{"Đủ điều kiện so sánh nhiều phương án?"}
    H -->|Có| I["Dựng, chấm điểm và chọn ứng viên"]
    H -->|Không| J["Dựng theo dữ liệu hiện có"]
    D --> K["Căn độ sâu theo biên các góc vuông góc"]
    E --> L["So sánh ứng viên và tối ưu theo ánh sáng"]
    F --> M["Khớp hình vòng bằng CPU"]
    G --> N["Mesh và thông tin lựa chọn"]
    I --> N
    J --> N
    K --> N
    L --> N
    M --> N
```

| Chế độ | Khi nên dùng | Điều kiện đáng chú ý |
| --- | --- | --- |
| `classic` | Cần mốc so sánh với đường dựng thể tích ban đầu | Có thể chạy từ một ảnh. |
| `standard` | Vật thể tổng quát | Tự chọn nhánh theo dữ liệu và thư viện đã cài. |
| `support` | Muốn dùng thông tin bề mặt từ nhiều hướng | Cần năm hướng đã căn và bản đồ depth, normal. |
| `clay` | Vật liệu mờ, đồng màu, ánh sáng tương đối nhất quán theo camera | Cần năm hướng đã căn, depth, normal và nhóm `surface`. |
| `sweep` | Vòng kín, vòng có khe hoặc dạng vòng được hỗ trợ | Cần năm hướng đã căn và nhóm `surface`. Bỏ qua MoGe. |

Trong [geometry/reconstruction.py](src/viewsculpt/geometry/reconstruction.py), nhánh so sánh nhiều phương án của `standard` cần đúng năm hướng đã căn, đủ depth và normal ở từng hướng, `steps > 0`, `thickness = carve = 1` và hàm kiểm tra giao nhau của libigl. Nếu thiếu libigl, báo cáo `multiview` ghi lý do quay về nhánh cơ bản. Thêm ảnh đáy làm thay đổi điều kiện chọn nhánh này.

## 6. Render ngược và tối ưu

Vòng lặp dưới đây áp dụng cho các ứng viên đi qua [refine.py](src/viewsculpt/refinement/refine.py). Sweep, một số ứng viên chuyên biệt và các bước hiệu chỉnh Clay có quy tắc riêng.

```mermaid
flowchart TD
    A["Mesh khởi đầu"] --> B["Render về từng camera đầu vào"]
    C["Mask, normal nếu có và độ sáng ảnh gốc"] --> D["Tính sai lệch trên từng góc"]
    B --> D
    D --> E["Lấy chi phí trung bình và ghi trace"]
    E --> F["Giữ mesh có chi phí thấp nhất đến hiện tại"]
    F --> G{"Còn bước tinh chỉnh?"}
    G -->|Có| H["Dịch đỉnh, làm mượt và hạn chế đảo tam giác"]
    H --> B
    G -->|Không| I["Trả về trạng thái tốt nhất đã ghi"]
```

`selected_step` chỉ bước có chi phí thấp nhất trong `trace`. Các bước hiệu chỉnh sau đó có thể tiếp tục thay đổi mesh. Khi đánh giá kết quả cuối, nên render lại chính file GLB đã xuất.

## 7. Kiểm chứng bằng góc nhìn riêng

```mermaid
flowchart TD
    A["Mesh chuẩn"] --> B["Render các ảnh dùng để dựng"]
    A --> C["Render góc 37° để đánh giá"]
    B --> D["ViewSculpt"]
    D --> E["GLB dựng lại"]
    E --> F["Render lại các góc đầu vào"]
    E --> G["Render góc 37°"]
    B --> H["Đo độ khớp ở góc đã thấy"]
    F --> H
    C --> I["Đo sai số ở góc giữ riêng"]
    G --> I
    E --> J["Kiểm tra cấu trúc mesh"]
    H --> K["Báo cáo benchmark"]
    I --> K
    J --> K
```

| Chỉ số | Ý nghĩa | Kết quả tốt hơn |
| --- | --- | --- |
| `iou` | Tỷ lệ giao trên hợp của hai mask | Gần 1 |
| `edge_p95` | Phân vị 95 của khoảng cách giữa các đường biên | Thấp hơn |
| `depth_mae` | Sai số tuyệt đối trung bình của độ sâu vùng chung | Thấp hơn |
| `relative_depth_mae` | Sai số sau khi trừ độ lệch độ sâu trung vị | Thấp hơn |
| `normal_deg` | Góc lệch trung bình giữa các pháp tuyến | Thấp hơn |
| `detail_corr` | Tương quan chi tiết độ sâu sau khi loại phần biến thiên chậm | Gần 1 nếu có đủ biến thiên |
| `detail_mae` | Sai số biên độ chi tiết độ sâu | Thấp hơn |

[metrics.py](src/viewsculpt/evaluation/metrics.py) đo trên hai bản render cùng hệ tọa độ. Kiểm tra mesh kín, hướng tam giác và giao nhau là các phép kiểm riêng. Nếu chỉ có ảnh đầu vào, không thể đo trực tiếp sai số độ sâu thật ở vùng khuất.

Góc 37° không tham gia dựng hình trong bộ benchmark chuẩn. Các mẫu đã được dùng để cải tiến thuật toán, nên kết quả phản ánh hồi quy trên bộ phát triển. Để đánh giá khả năng xử lý vật thể mới, cần giữ riêng cả vật thể thử nghiệm.

## 8. Bản đồ mã nguồn

Trong `src/viewsculpt/`, `pipeline.py` điều phối tám package. `inputs/` chuẩn bị ảnh, `inference/` chạy Core ML, `geometry/` dựng khối, `fusion/` ghép các góc và `refinement/` tinh chỉnh. `appearance/` xử lý màu, `mesh/` render và ghi GLB, `evaluation/` đo sai số. Các script nghiên cứu nằm ngoài wheel.

Mã mới dùng đường dẫn package đầy đủ, ví dụ `from viewsculpt.evaluation.metrics import score`. [Lớp tương thích](src/viewsculpt/_compat.py) giữ tên module cũ cho các script đã có.

```mermaid
flowchart TD
    A["CLI hoặc Python API"] --> P["pipeline.py · reconstruct"]
    P --> I["inputs/preparation.py · prepare_inputs"]
    I --> G["geometry/reconstruction.py · reconstruct_geometry"]
    I -->|Màu nguồn| C["appearance/coloring.py · vertex_colors"]
    G -->|Đỉnh, tam giác và báo cáo| C
    C --> R["result.py · Result"]
    R --> S["mesh/model.py · GLB"]
    R --> T["JSON · thông số và lịch sử lựa chọn"]
```

| Khi cần kiểm tra | Bắt đầu từ |
| --- | --- |
| Mask sai, ảnh lệch tâm hoặc sai hướng | [images.py](src/viewsculpt/inputs/images.py), [registration.py](src/viewsculpt/inputs/registration.py), [subpixel.py](src/viewsculpt/inputs/subpixel.py) |
| Thiếu dự đoán depth hoặc normal | [inputs/preparation.py](src/viewsculpt/inputs/preparation.py), [coreml.py](src/viewsculpt/inference/coreml.py), [MoGe.swift](src/viewsculpt/inference/MoGe.swift) |
| Sai độ dày, nhánh hình học hoặc phần bị che | [geometry/reconstruction.py](src/viewsculpt/geometry/reconstruction.py), [volume.py](src/viewsculpt/geometry/volume.py), [multiview.py](src/viewsculpt/fusion/multiview.py), [support.py](src/viewsculpt/fusion/support.py) |
| Lòng vật thể, quai, khe hẹp | [clay.py](src/viewsculpt/fusion/clay.py), [clay_finish.py](src/viewsculpt/refinement/clay_finish.py), [sweep.py](src/viewsculpt/fusion/sweep.py) |
| Màu đỉnh hoặc bóng đổ dính vào màu | [coloring.py](src/viewsculpt/appearance/coloring.py), [pigment.py](src/viewsculpt/appearance/pigment.py), [albedo.py](src/viewsculpt/appearance/albedo.py) |
| Xuất file và đọc báo cáo | [result.py](src/viewsculpt/result.py), [mesh/model.py](src/viewsculpt/mesh/model.py) |

## 9. Chạy thử và đọc kết quả

Sau khi [cài môi trường](README.md), thử đường CPU bằng ảnh có sẵn trong repo.

```sh
source env.sh
viewsculpt build examples/assets/knight/input.webp --cpu --size 192 -o output/exports/knight.glb
```

Với năm ảnh đã căn trong thư mục `views/`, dùng lệnh sau. Để kích hoạt nhánh so sánh nhiều phương án, cấu hình `VIEWSCULPT_MODEL` và cài nhóm `surface` trước khi chạy.

```sh
viewsculpt build views/front.png \
  --back views/back.png --left views/left.png \
  --right views/right.png --top views/top.png \
  --aligned --fusion standard --size 192 -o output/exports/object.glb
```

Mở JSON cùng tên và đọc `views`, `normal_views`, `depth_views` trước khi kết luận mô hình đã chạy. Sau đó xem `trace`, `selected_step` và các mục xuất hiện theo nhánh như `multiview`, `clay`, `well` hoặc `sections`.

Xem thêm [hướng dẫn dựng hình](docs/reconstruction.md), [benchmark và viewer](benchmarks/README.md) và [bộ dữ liệu hồi quy độc lập](datasets/README.md).
