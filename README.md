# ViewSculpt

Thư viện Python tạo mesh tĩnh GLB từ ảnh một vật thể hoặc vài góc nhìn trực giao. Gói hỗ trợ ảnh RGB nền đều, PNG trong suốt, mask riêng, ảnh clay và màu đỉnh. Đã thử trên Mac mini M4. Thư viện không yêu cầu Blender. Trình xem Three.js ở results/viewer.html mở trực tiếp bằng trình duyệt.

[Audit .70 · Ánh sáng và độ sâu lòng](audit/joint70/release/README.md) · [Xoay và cắt 10 bộ](audit/joint70/release/orbit.html) · [38 bộ .68](audit/rings68/release/orbit.html)

Từ .68 đến .70, sai số độ sâu lòng trung bình trên bốn mẫu nón cụt mới giảm từ 29,66 xuống 1,04 px. Khi ảnh không phân biệt được chiều sâu, xem cảnh báo trong `multiview.cavity_depth`. Các số liệu chỉ áp dụng cho bộ ảnh tổng hợp đã kiểm tra.

[Audit .67 · Độ sâu lòng cốc](audit/vessel67/release/README.md) · [Xoay 22 bộ](audit/vessel67/release/orbit.html) · [Sáu ca mới](audit/vessel67/release/transfer.png)

Bản .67 cải thiện 17/22 ca hình trụ và nón cụt, gồm 4/6 ca mới. Lòng cốc vẫn có thể bị lấp đầy khi cách chia tam giác khác hoặc ảnh thiếu tín hiệu sáng tối.

[Audit .66 · Bình tròn và rãnh](audit/radial66/release/README.md) · [Xoay 9 bộ](audit/radial66/release/orbit.html) · [Lỗi lòng cốc](audit/radial66/release/cavity.png)

Bản .66 cải thiện hình khối ở ba mẫu tròn gồm bốn bộ ảnh. Mới một trong bốn ca bổ sung cải thiện. Độ sâu lòng cốc còn sai lớn.

[Audit .65 · Ánh sáng và hình khối](audit/cross65/release/README.md) · [Xoay 11 bộ](audit/cross65/release/orbit.html) · [Kiểm tra ảnh có texture](audit/cross65/release/materials.png) · [Vòng .64](audit/light64/release/README.md)

Bản .65 cải thiện 6/90 mesh, gồm 1/6 ca mới. Vật liệu có vân và các chân che khuất vẫn có thể gây sai hình học.

[Audit .63 · Phân biệt chân bị che bằng RGB](audit/cues63/release/README.md) · [Xoay 14 bộ](audit/cues63/release/orbit.html) · [Hai vật thể cho cùng năm ảnh](audit/cues63/release/identical.png)

Bản .63 sửa bốn ca khó của .62 và cải thiện 5/10 ca mới cùng họ. Khi không đủ tín hiệu để xác định thứ tự chân, hình khối có thể sai dù khớp cả năm mask.

[Audit .62 · Trục chân bị che khuất](audit/axis62/release/README.md) · [Xoay 15 mẫu](audit/axis62/release/orbit.html) · [Tám ca mới](audit/axis62/release/transfer.png)

Bản .62 sửa ghế nghiêng đã tách đôi ở .61, cải thiện 4/8 ca mới cùng họ hình học. Trường hợp nhiều chân chồng nhau ở cả hai trục vẫn có thể dựng sai dù khớp toàn bộ đường bao.

[Audit .61 · Chân bị che khuất](audit/evidence61/release/README.md) · [Xoay 54 mẫu](audit/evidence61/release/orbit.html) · [Sáu ca mới](audit/evidence61/release/transfer.png)

Bản thử nghiệm .61 ghép các đoạn chân ở hai hướng vuông góc khi có đủ dữ liệu. Trong sáu ca mới, một ca cải thiện và năm ca giữ nguyên. Ghế nghiêng vẫn tách thành hai phần.

[Audit .60 · Chân và nhánh khuất](audit/trace60/release/README.md) · [Xoay từng mẫu](audit/trace60/release/orbit.html) · [Đối chiếu với .58](audit/trace60/release/compare.png)

[Audit .57 · So sánh năm góc nhìn](audit/general57/release/README.md) · [Xoay 31 ca](audit/general57/release/orbit.html) · [Ảnh trước và sau](audit/general57/release/compare.png)

Khi có đúng năm hướng đã căn, đủ bản đồ độ sâu và pháp tuyến, steps lớn hơn 0, thickness và carve bằng 1 cùng thư viện libigl, standard tự so sánh hai cách dựng trước khi chỉnh đường bao. Dùng `--fusion classic` để giữ cách dựng cũ. Bước so sánh cần thêm thời gian.

Khi đường bao còn nhiều lỗi hoặc mesh bị vỡ dù năm ảnh đều có đường bao liền, thư viện có thể thử ghép các dải hẹp theo độ sâu từ hai phía. Cách này giả định trục đứng Y và cần nhiều lát cắt liên tiếp có đủ bằng chứng. Trong JSON, xem `multiview.trace` nếu có đề xuất, `accepted` cho biết đề xuất được chọn hay bị loại. `multiview.selected` bằng `trace` khi dùng kết quả này. Số pixel sai từng hướng không được tăng so với phương án trước, tuy nhiên từng vị trí sai có thể thay đổi. Kiểm tra riêng chân bị che và mặt dưới khi xoay.


## Vùng khuất giữa bốn chân

Với Clay và năm góc trước, sau, trái, phải, trên, sau khi xác định được bốn chân tách rời và một phần bụng cong, ViewSculpt thử giảm phần dư ở mặt trong theo bán kính từ ba hướng trên cùng tiết diện. Thư viện giữ cố định các mặt chạm tia ảnh đầu vào và giảm hiệu chỉnh ở chỗ chân phình ra. Xem `inner` trong báo cáo JSON nếu bước này được thử. Bước này giả định tiết diện chân gần đối xứng tâm. Khi hai biên đối diện cùng thu hẹp khe giữa chân ít nhất hai pixel trong ba hàng liền nhau, thuật toán giảm co ở gần gờ đó. Khi cả hai hướng đều cho thấy một gờ nhỏ, phạm vi bảo vệ hẹp hơn. Chỉ làm mượt trên đỉnh đã có hiệu chỉnh. Nếu không đo được phần bụng giữa chân, thư viện kiểm tra thêm năm lát cắt, mỗi lát phải có bốn đường bao kín tách biệt và các cung chân phải khớp tốt với ellipse. Nếu một vài tia ảnh bị lệch độ sâu, thư viện giữ nguyên vùng lân cận và thử lại tối đa ba lần. Bỏ qua nếu có ảnh đáy, nếu thay đổi đường bao đầu vào hoặc làm thay đổi độ sâu đầu vào quá 0,1 pixel so với mesh trước bước này. Vật thể có chi tiết khuất bất đối xứng vẫn cần kiểm tra thủ công.

## Màu khi xem GLB

Thêm `--unlit` khi muốn xem màu ảnh trong trình đọc hỗ trợ KHR_materials_unlit. Cờ này bật màu đỉnh và chuyển RGB ảnh sRGB 8-bit sang COLOR_0 tuyến tính 16-bit. Trong Python dùng `reconstruct(..., color=True)` rồi `result.save("model.glb", unlit=True)`. Có thể kết hợp với `--relative-color` để thử tách ánh sáng trên mẫu clay có ít mảng sơn. Màu ảnh gốc vẫn có thể chứa bóng đổ. Chế độ này không phản ứng với đèn trong scene. Giữ cách xuất mặc định cho các pipeline cũ. Đã kiểm tra với trimesh 5.2.4.

## Dùng trong project này

Chạy từ thư mục viewsculpt. Môi trường .venv và mô hình Core ML của project đã có sẵn trên máy thử.

```sh
source env.sh
viewsculpt build results/panel/front.png --aligned --size 192 -o my-model.glb
viewsculpt build results/otter/front.png --left results/otter/left.png --back results/otter/back.png --aligned --size 192 -o my-otter.glb
viewsculpt compare results/otter/truth.glb my-otter.glb --angles front left back 37 --size 192
```

## Căn chỉnh các ảnh trực giao

Khi năm ảnh vuông front, left, back, right, top có cùng tỷ lệ nhưng vật thể lệch vị trí, dùng `--auto-align` hoặc `reconstruct(..., auto_align=True)`. Có thể thêm bottom. Tùy chọn này tự bật `aligned`, chỉ bù dịch chuyển nguyên ở kích thước dựng, tối đa 1/8 cạnh ảnh trên mỗi trục. Bước này chạy trước tách màu và dự đoán độ sâu. Ảnh, mask và các bản đồ có sẵn đi cùng nhau. Không bật tùy chọn thì xử lý như trước.

```sh
a=audit/register/release/pig
viewsculpt build "$a/front.png" --left "$a/left.png" --right "$a/right.png" --back "$a/back.png" --top "$a/top.png" --auto-align --fusion clay --size 192 -o pig.glb
```

Có thể kiểm tra trước bằng `views, report = viewsculpt.register_views(viewsculpt.prepare(images, 192, aligned=True))` trên CPU. JSON `registration.shifts_yx` ghi số pixel bù theo thứ tự xuống và sang phải, dấu âm là lên hoặc trái. `fixed_views` liệt kê ảnh giữ nguyên. Không có mốc ngoài để biết vị trí tuyệt đối. Khi nhiều ảnh cùng lệch, mesh có thể dịch so với gốc. Thư viện ưu tiên giữ nguyên nhiều ảnh nhất khi chỉ cần chỉnh tối đa hai ảnh, sau đó ưu tiên tổng dịch chuyển nhỏ.

Cần thấy trọn vật thể và còn viền trống. Dữ liệu không tương thích có thể báo ValueError trước khi dựng. Bộ kiểm tra không phát hiện được mọi sai khác. Không dùng để sửa tỷ lệ, góc xoay, phối cảnh hay các hình không nhất quán. [Kiểm tra và giới hạn](audit/register/release/README.md).

### Dịch dưới một pixel trên PNG

Với ảnh vật thể đục có nền trong suốt, nếu ảnh từng được tịnh tiến bằng nội suy bilinear, thử `--subpixel` hoặc `reconstruct(images, subpixel=True)`. Tùy chọn này bao gồm `--auto-align`. Truyền ảnh RGBA gốc theo tên camera để còn thông tin alpha. Có thể kiểm tra riêng trên CPU bằng `views, report = viewsculpt.prepare_registered(images, 192)`.

```sh
a=audit/subpixel/release/pig
viewsculpt build "$a/front.png" --left "$a/left.png" --right "$a/right.png" --back "$a/back.png" --top "$a/top.png" --subpixel --fusion clay --size 192 -o pig-subpixel.glb
```

Bước này ước lượng phần lẻ từ các biên alpha rồi thử tạo lại alpha đầu vào. Nếu sai quá 3/255 ở bất kỳ pixel nào, thư viện quay về căn nguyên pixel trên ảnh đó. Ảnh RGB hoặc ảnh có mask riêng cũng giữ cách căn nguyên pixel. Thành phần `registration.subpixel_yx` trong JSON chỉ ghi camera đã khôi phục, `shifts_yx` là phần nguyên, `total_shifts_yx` là tổng, đều theo pixel ở độ phân giải dựng. Khôi phục màu là xấp xỉ. Không giả định sửa được ảnh đã khử răng cưa khi render, ảnh có độ trong suốt tự nhiên hay camera khác góc. [Xem điểm từng góc và các ca bị lùi](audit/subpixel/release/README.md).

## Dựng vòng kín và vòng có khe hẹp trên CPU

Với năm ảnh trực giao đã căn của một vòng hoặc hai vòng nối liền, thử `--fusion sweep`. Cần cài nhóm `surface`. Chế độ này dùng CPU, bỏ qua mô hình dự đoán, khớp đường tâm từ biên ảnh và tinh chỉnh tiết diện theo ánh sáng. Đầu vào cần vật liệu đồng nhất, ánh sáng khuếch tán theo camera, thấy rõ lỗ ở ít nhất một hướng. Giữ thickness và carve bằng 1. Tham số steps, detail và tiles của pipeline dự đoán không điều khiển bước khớp này.

```sh
a=audit/tubes/release/double
viewsculpt build "$a/front.png" --left "$a/left.png" --right "$a/right.png" --back "$a/back.png" --top "$a/top.png" --aligned --cpu --fusion sweep --size 192 -o double.glb
```

Trong Python dùng `reconstruct(images, size=192, aligned=True, fusion="sweep", model=None)`. Nếu không có phương án đủ khớp, Sweep trả ValueError. Với vật thể khác, dùng Clay như trước. Clay tự so thêm Sweep khi có lỗ đủ lớn và chỉ thay lưới cũ khi sai số kiểm tra giảm ít nhất 20% cùng các điều kiện về biên và lỗ. Trường `sweep.paths` ghi số vòng, `sweep.scores` ghi lỗi ảnh và `sweep.residual_regions` ghi kích thước vùng sai ánh sáng lớn nhất mỗi góc. Các kiểm tra không bảo đảm khe hở bị che kín sẽ được phát hiện. [Kết quả và giới hạn](audit/tubes/release/README.md).

Khi một vòng có vùng sai sáng tập trung, Sweep còn thử mở một khe hẹp. Bước này cần bằng chứng từ ít nhất hai trục chiếu, cải thiện cả vùng sáng lẫn tối và kiểm tra hai mặt đầu. Vệt sơn, bóng đổ, khe quá rộng hay vật liệu không đồng nhất có thể khiến Sweep từ chối. Clay vẫn có thể chọn phương án khác. Nếu khe được chấp nhận, JSON có `sweep.arc`. Trường `center` và `width` đo theo 256 khoảng dọc đường tâm tuần hoàn, không phải pixel. `gain` là mức giảm lỗi cục bộ theo thứ tự `views`. `euler` bằng 2 cho một đoạn cong có hai đầu bịt kín. Với ví dụ trên, thay đường dẫn ảnh bằng `audit/slit/release/gap` để thử vòng hở. [Kết quả và các trường hợp từ chối](audit/slit/release/README.md).

## Thử nghiệm năm ảnh clay

Hai chế độ mới trong mã nguồn và wheel thử nghiệm ở `audit/slit/release` dùng ảnh trực giao cùng tỷ lệ và tâm. Chế độ mặc định `standard` giữ nguyên. Wheel cũ trong dist chưa có các tùy chọn này.

- `--fusion support` khớp độ sâu theo biên của các ảnh vuông góc và kết hợp các dự đoán theo hướng pháp tuyến. Cần đủ năm hướng front, back, left, right, top với `--aligned` và mô hình MoGe. API cũng nhận năm View có cả normal và depth do người dùng cấp với model=None. Giữ thickness và carve bằng 1.
- `--fusion clay` thêm tối ưu biến dạng B-spline bốn mức, mỗi mức 20 bước, theo ánh sáng và biên. Dùng cho vật liệu đồng nhất, ít phản chiếu, ánh sáng giống nhau theo camera. Màu vẽ, bóng đổ và ánh sáng không nhất quán có thể gây biến dạng. Tham số steps chỉ điều chỉnh bước tinh chỉnh trước đó. Clay thử standard và support. Khi có bước nhảy độ sâu trong vật thể, Clay còn thử phương án occlusion để giữ ranh giới che khuất. Phương án này dự đoán vùng trống theo từng camera, kiểm tra mức mất hình chiếu trên cả ba trục và yêu cầu số Euler của lưới support được giữ nguyên. Clay yêu cầu mỗi ứng viên là một khối kín rồi so sánh lỗi ánh sáng và biên trên ảnh đầu vào. Xem initialization và comparison trong JSON. Giá trị clay.selected bằng 0 nghĩa là giữ lưới khởi đầu được chọn. Thử nhiều phương án làm tăng thời gian xử lý. Chế độ này tự bật kiểm tra giao nhau.
- Khi hai cặp ảnh đối diện đều có nhiều dải tách rời, Clay còn thử `branches` để loại phần nối mỏng và `tracks` để ghép đầu nhánh theo chiều cao và độ sâu từ trên. Tracks phù hợp với 2–8 nhánh có đầu nhìn rõ ở ít nhất một hình chiếu, hướng lên trên, mọc từ đế gần ellipsoid hoặc hộp bo góc. Khi ghép thất bại, thuật toán thử khôi phục đầu nhánh bị che bằng cực đại độ sâu từ trên và kiểm tra lại hai đường viền. Mỗi nhánh dùng đường thẳng hoặc cong bậc hai với bán kính thay đổi tuyến tính. Phương án này bỏ qua bước refine theo độ sâu đơn lớp và đi thẳng đến tối ưu Clay. Trường `tracks` trong JSON của phương án thắng ghi lại tham số và độ khớp hình chiếu trước tinh chỉnh.
- Sau khi chọn lưới Clay thông thường và có biến dạng được chấp nhận, thư viện ước lượng lại ánh sáng rồi thử thêm bốn mức với bước nhỏ. Xem `relight` trong JSON. Tracks giữ nguyên. Nếu các hình chiếu trước, sau và trên gần đối xứng trái phải và độ sâu có bước nhảy, Clay thử thêm `bilateral` với ánh sáng phản chiếu và so điểm trên ảnh thật đầu vào. Khi các ứng viên thông thường đều thất bại, `dominant` có thể bỏ những khối rời rất nhỏ trong Support sau khi kiểm tra phần ảnh bị mất. Xem `cleanup` để biết diện tích ảnh bị mất. Nếu vẫn chưa có kết quả, `connection` thử nối hai mảnh trong vùng ít nhất hai hình chiếu vuông góc cùng thiếu vật liệu. Bước này kiểm tra số lỗ xuyên trước và sau khi nối. Các bước dự phòng dành cho một vật thể liền khối và vẫn có thể suy đoán sai cấu trúc bị che.
- Khi một hướng thấy 4, 6 hoặc 8 dải hẹp kéo dài và hướng vuông góc thấy hai nhóm, Clay thử thêm `limbs`. Hai bản đồ độ sâu đối diện giúp xếp thứ tự các dải, sau đó thuật toán lần theo chúng từ đầu mút về thân. Giả định hai nhóm có số nhánh bằng nhau. Khi cả hai hướng tách được cùng số dải, thư viện thử ghép một đối một qua độ sâu và vị trí. Khi chỉ có ảnh trên cho một trục, thuật toán chỉ so thứ tự cục bộ của các cặp cách xa nhau. Với các thanh dài gần thẳng đứng và xòe ra, độ sáng ở hai hướng đối diện có thể giúp phân nhóm khi độ sâu ít phân tách. Nếu có tín hiệu này, lưới ít diện tích hơn ít nhất 15% có thể được chọn khi lỗi tăng dưới 0,5 đơn vị xám trên mỗi pixel vật thể và tỷ lệ sai mask mỗi hướng tăng dưới 0,2 điểm phần trăm. Xem `area_comparison` trong JSON. Kiểm tra `comparison`, `limbs` và `polish` trong JSON. Phương án này tăng thời gian xử lý khi có đủ tín hiệu.
- Sau khi chọn phương án Clay, nếu ít nhất 10% pixel bên trong có độ tương phản cục bộ trên 4 mức xám, thư viện thử tinh chỉnh bằng cách lan truyền dịch chuyển theo cạnh lưới ở ba mức rồi tối ưu L-BFGS. Giữ nguyên các mặt tam giác. Chỉ nhận khi lỗi ánh sáng và biên giảm hơn 1%, đồng thời kiểm tra lại từng hướng, vùng lỗ và tự giao. Xem `surface_detail` trong JSON. Bước này dùng lại năm ảnh gốc, có thể nhầm hoa văn với hình nổi và tăng thời gian dựng.
- Nếu lưới Clay còn sai lệch ánh sáng và các bước nhảy độ sâu ở vùng ít tương phản, thư viện thử dựng lại lưới từ năm bản đồ độ sâu render, lọc trung vị rồi khớp ảnh lại, tối đa ba lượt. Có thể thay đổi đỉnh và mặt. Xem `envelope` trong JSON để biết lượt được chọn, lỗi và kết quả kiểm tra cuối. Các trường trước đó mô tả lưới trước khi dựng lại. Bước này tăng thời gian chạy, có thể làm mất chi tiết khuất.
- Với rãnh thẳng dài có đủ bốn cạnh sáng tối và đáy thấp hơn bề mặt xung quanh, Clay thử dựng lại thành bo tròn rồi khớp lại năm ảnh. Cần manifold3d trong nhóm surface. Thuật toán giả định ban đầu độ sâu bằng bề rộng miệng rãnh. Năm ảnh có thể giống hệt nhau ở nhiều độ sâu. Các ngưỡng pixel được thử ở 192 px. Xem `grooves` trong JSON để biết vùng phát hiện, giả định và kết quả chọn. Xem [kiểm tra giới hạn](audit/relief19/release/README.md).
- Với `--fusion clay --separate-paint` hoặc `separate_paint=True`, ước lượng độ sáng tương đối của các mảng màu từ biên giữa các màu trong năm ảnh trước khi dự đoán hình học. Phù hợp một vật liệu nền chiếm đa số và ít mảng sơn màu rõ rệt. Với mép mềm, thư viện còn thử ước lượng độ sáng theo mức pha của mỗi màu nếu không khớp được bảng màu rời rạc. Chỉ bật khi cần. Xám trên nền xám, bóng đổ, phản xạ, chuyển màu và biên trùng nếp gấp có thể gây lỗi. Xem `paint_separation` trong JSON, `changed` là số pixel được chọn. `--color` vẫn lấy màu gốc. Bản đồ độ sâu và pháp tuyến do người dùng cung cấp được giữ nguyên. Xem [kiểm tra tách màu](audit/pigment/release/README.md).
- `--relative-color` hoặc `relative_color=True` bật cả tách sơn và xuất màu đỉnh. Chia RGB gốc cho độ sáng đã ước lượng rồi nhân 180 để giảm bóng đèn dính vào màu đỉnh. Đây là màu tương đối trong không gian ảnh, có thể bị cắt sáng. Nếu thiếu bằng chứng tách sơn, thư viện dùng màu gốc và ghi `relative_color.applied=false`. Xem [ví dụ GLB](audit/pigment/release/orb-unlit.glb).
- Trong `clay`, trường `arches` ghi quyết định tách chân ngắn khi thấy hai dải chân ở cả hai trục và đường bụng cong thu hẹp. Đáy được ước lượng từ mesh. Phương pháp có thể đoán sai phần khuất. Chỉ nhận khi điểm lỗi ảnh giảm trên 1%, số pixel sai mặt nạ tăng dưới 0,2% diện tích vật thể ở từng ảnh và mesh qua kiểm tra hình học.
- `normal_fit` trong Clay tinh chỉnh đỉnh theo pháp tuyến bề mặt. Khi mặt nạ cho phép đối xứng trái–phải, thuật toán dùng thêm quan sát phản chiếu và đổi hướng đèn tương ứng. Bề mặt và màu sơn có thể không đối xứng dù đường bao khớp. Với chân ngắn, kiểm tra thêm `arches.normal_fit` và `reflected_arch_trial` trong JSON.
- `--check-surface` kiểm tra vị trí đỉnh float32, giảm chuyển động quanh tam giác quá nhỏ hoặc tự giao và kiểm tra lại. Nếu cần, chương trình giảm dịch chuyển toàn lưới hoặc quay về hình học ban đầu. Nếu không tìm được lưới đạt kiểm tra thì báo lỗi. Xem surface.checks, changed và fallback. Tùy chọn này không đảm bảo đúng số bộ phận, số lỗ hoặc độ giống. Cần libigl, cài qua nhóm surface.

Ví dụ từ thư mục viewsculpt, sau khi cấu hình VIEWSCULPT_MODEL và cài gói có nhóm surface. Bắt đầu với size 192. Bộ nhớ trường thể tích tăng theo lập phương kích thước.

```sh
python -m pip install '.[surface]'
d=audit/organic/closed
viewsculpt build "$d/front.png" --left "$d/left.png" --right "$d/right.png" --back "$d/back.png" --top "$d/top.png" --aligned --size 192 --fusion clay -o rabbit-test.glb
```

Mẫu thử Stanford Bunny dùng cho nghiên cứu, nguồn [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/). Xem điều kiện sử dụng ở nguồn trước khi dùng mô hình hay ảnh cho mục đích thương mại.

## Cài ở nơi khác

Dùng Python 3.12. Có thể cài từ mã nguồn bằng pip install . hoặc cài wheel.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install dist/viewsculpt-0.1.0-py3-none-any.whl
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

## Kiểm tra

```sh
source env.sh
python -m pip install pytest
pytest -q tests/test_api.py
python bench/run.py
python bench/frozen.py
python bench/report.py
VIEWSCULPT_BENCH=1 pytest -q
python bench/examples.py
python viewer/pack.py
```

Bộ benchmark dùng mesh rái cá gốc trong ../single-view/sculpt.glb. Các hình còn lại tạo bằng công thức trong bench. Các ví dụ dùng ảnh project. Từ gói nguồn di động có thể dùng bản sao trong assets. Thư viện import được độc lập với benchmark. Trình xem có sẵn bundle Three.js. Khi sửa giao diện, bundle lại viewer/app.js bằng esbuild với --bundle --minify --outfile=viewer/bundle.js.

Đọc results/report.md, results/measurements.csv và results/comparison.png. Hình tại 37° chỉ dùng để đánh giá và xem xét kết quả. Đã có điều chỉnh thuật toán sau khi xem các mẫu. Các phép kiểm là hồi quy trên bộ phát triển. Ảnh đồ họa có viền đậm, đuôi, phần bị che, mặt sau và độ dày tuyệt đối vẫn có thể sai. GLB chưa rig, chưa retopology và chưa bảo đảm phù hợp in 3D.

## Lỗi chiều sâu đã phát hiện

Bài frozen.py tạo một vật thể có hai hốc và ánh sáng từ dưới. Lần đầu mẫu này làm lộ lỗi đảo lồi lõm. Bộ giải relief.py hiện kiểm tra hướng sáng từ mép vát và giải lại chiều sâu nếu mâu thuẫn với normal dự đoán. Mẫu đã trở thành kiểm thử hồi quy sau khi điều chỉnh. Số đo riêng nằm trong results/frozen/features.json. Tên frozen là tên thư mục thử nghiệm, không hàm ý tập kiểm định mù.

### Experimental calibrated shadows

For a single straight-walled opening with a flat floor, provide five aligned orthographic images. Choose one camera and capture its matte surface twice with opposed light directions. The second exposure must have the same object mask. Use the same projected light slope with both components negated for the second exposure.

```python
result = viewsculpt.reconstruct(
    images, size=192, aligned=True,
    shadow_lights=("top", 0.40, -0.25),
    shadow_opposite="top-second.png",
)
print(result.report["shadow"])
```

The slope points toward the light from a surface sample, measured in image pixels per depth pixel. Right and down are positive. On the CLI use `--aligned --shadow-lights top 0.40 -0.25 --shadow-opposite top-second.png`. Alternatively store the first exposure in the red channel and the second in blue and omit `shadow_opposite`. An ordinary color photograph does not encode this information. Vertex colors will include the exposure colors if requested. Install the surface extra to enable mesh cutting.

The method fits the height at which each pixel's light ray would reach a wall. It requires consistent movement of the shadow and can decline a cut. The reported interval is a pixel sampling range under the lighting model, not statistical confidence. Sloped walls, colored patterns, specular highlights, soft shadows, multiple lights, through-holes and unknown calibration may yield incorrect depths. With plain matching contours it can replace the exterior with a lightly chamfered box or an extruded round profile, recorded under `exterior`. The interval records the best fitting discrete shadow thresholds. Subpixel sampling and noise can shift those thresholds. Inspect the exported mesh. The feature is off by default.

Use `--flat` or `result.save(path, flat=True)` for hard surfaces with sharp rims. This duplicates each triangle's vertices in the GLB so adjacent faces can carry distinct normals. It leaves reconstructed geometry unchanged. Use the welded mesh for topology checks and editing. Flat shading can reveal tessellation on rounded surfaces and increases file size.

For five aligned views at default geometry settings, the standard pipeline also checks for matching constant sections in the front and side silhouettes. It can simplify uniform rectilinear layers and faceted circular cylinders with an optional centered post. Requires the surface extra. See `report["sections"]` for selection, segmentation and silhouette errors. A true `shared_span` means separate parts are assigned the same orthogonal extent. Hidden depth differences and relief with no visible shading can be lost. This check skips calibrated shadow runs and preserves the existing mesh unless the contour error improves without regression in another input view.

### Upright parts on a rectangular base

With the same five aligned views, the standard path also tests separated rectangular footprints. A top pigment boundary must be supported by the visible side colors and every projected mask. The result can replace geometry even on a silhouette tie. For uniformly colored parts, the height method assumes exactly one front run per side run. Matching heights do not prove the absence of additional hidden parts. See `result.report["sections"]` for the method and selection. Box coordinates are half-open pixel intervals [row start, row end, x start, x end, z start, z end] with z increasing down the top image. For ambiguous one-to-one assignments, the primary mesh is retained and `result.section_alternatives()` yields uncolored hypotheses. Use `--section-alternatives NEW_DIRECTORY` with build to export these GLBs. This covers up to five runs per axis, may yield up to 120 assignments, and does not enumerate arbitrary hidden geometry. Requires the surface extra. If no such assignment is reported, no directory is written.

### Relative diffuse color

Use `--estimate-albedo` or `reconstruct(..., estimate_albedo=True)` for three or more aligned standard views under the same camera-relative diffuse light. This implies vertex color and is incompatible with calibrated shadow inputs. The fit uses log intensity ratios of visible, color-consistent vertex pairs. It estimates one directional light plus ambient illumination, with peak gain normalized to one in input RGB space. The light parameters in `report["albedo"]` are horizontal and vertical slopes relative to the camera's positive Z axis, then the ambient fraction. A spatial subset tests the fit before accepting it. If the evidence is insufficient, the existing vertex paint is used. Use Result.save to encode sRGB colors into linear 16-bit glTF vertex colors with a rough nonmetallic material, or add --unlit for inspection. This estimates relative colors only. Unknown exposure, highlights, cast shadows, view misalignment, missing geometry and hidden surfaces can bias the result. Geometry is unchanged.

### Narrow connections and broad upper panels

In standard mode with five aligned views and the surface extra, the default geometry path checks for a short missing vertical strand between two components and for a collapsed upper panel on two supports. Strand repair requires aligned narrow foreground in opposing views. Panel recovery uses the upper profile, a shading transition in the top view and an enclosed opening in the front contour. Both can change topology. See `report["links"]` when the check runs. The strand approximates the connection as a thin continuous tube. The panel uses a solid profile and can lose details, especially on objects with a hollow upper part. Inspect novel views. These passes skip calibrated shadows and accepted section reconstructions.

For panels, the fallback tests the four horizontal camera directions. A consistent edge across the top image or a narrow side profile estimates missing depth. The rim method displaces the existing front surface, tapering toward the rear and checking the five masks, component count, genus and intersections. The report includes the axis and estimated rim distance in pixels. Inclined, hidden and asymmetric profiles can still be ambiguous.

The optional surface dependencies also enable a check for duplicate supports. If the mesh has more than four separate lower sections, the masks show four straight runs on each axis, and the upper rim identifies a direction, the solver tests all 24 pairings for a rectangular layout. The four-support interpretation is a prior. A real grid hidden below a platform can have identical silhouettes. Inspect the lower section when the links report includes feet or method feet.

The rounded profile pass fits a yawed and tilted rounded solid to opposing silhouettes and checks visible face interiors. On a supported panel it keeps the lower assembly. On a standalone block it also fits the top contour. It requires the optional surface dependencies, standard aligned input, 96–384 px and a clear oblique axis. Inspect report["links"]["profile"] for fitted extents, radius, angles and per-view errors. Unobserved cavities, trim and fine relief may be lost if they produce little visible contrast.

A supported panel with a measured thickness ratio of at least 1.5 and mean profile residual at most 0.14 px may accept a small increase in silhouette errors. New mismatches must be within the one-pixel boundary. Each view permits at most 0.2% of foreground pixels or 5% of image width in additional pixels, whichever is lower. The combined increase cannot exceed 5% of image width in pixels. At 192 px the combined maximum is 9 pixels. Check profile.before and profile.mask_errors.

For one or two straight stems with consistent projections the panel pass cuts at the platform and fits elliptical posts. It can reduce the number of holes by removing duplicate supports. It does not distinguish square from round posts from two width measurements. A front/back conflict, a nonuniform stem or an incompatible mesh can prevent a repair.
