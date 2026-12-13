# GLB Viewer

Mở `index.html` trực tiếp bằng trình duyệt hỗ trợ WebGL 2. Có thể chọn hoặc kéo thả một GLB tự chứa. Trình xem không tải texture từ mạng.

Chạy từ gốc repo để tạo một file HTML offline có sẵn model. Thay `work/model.glb` bằng GLB của bạn và chọn tên đầu ra mới.

```sh
python viewer/pack.py work/model.glb -o output/viewer/model.html
```

## Phát triển

Chỉ cần Node.js và npm khi thay đổi mã JavaScript hoặc chạy kiểm thử. `app.js` là mã nguồn. Hãy tạo lại `bundle.js` khi thay đổi nguồn để người dùng có thể mở trang trực tiếp.

```sh
npm --prefix viewer ci
npm --prefix viewer run build
npm --prefix viewer test
```

Kiểm thử tạo GLB tạm bằng Python và trimesh trong môi trường của repo. Dùng Chrome đã cài trên máy và GPU. Chạy `npm --prefix viewer test -- --pack-only` để chỉ kiểm tra đóng gói trên máy thiếu GPU. Trên macOS, trình duyệt thử nghiệm chạy với Metal. Giấy phép Three.js nằm trong [THREE-LICENSE.txt](THREE-LICENSE.txt).
