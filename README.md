# Hệ thống phát hiện vượt đèn đỏ & tự động trích xuất biển số xe

Dự án thị giác máy tính: phát hiện và theo dõi xe (YOLOv8n + ByteTrack), nhận diện trạng thái đèn
bằng HSV, bắt lỗi vượt đèn đỏ bằng hình học (quỹ đạo cắt vạch dừng ảo), đọc biển số Việt Nam
(YOLOv8n-plate + CLAHE + PaddleOCR + Regex), lưu bằng chứng và hiển thị bằng Streamlit.

Thiết kế cho máy cấu hình trung bình: chạy được trên **CPU** hoặc **GPU VRAM 4–6GB**.

---

## 0. Tình trạng hiện tại của dự án

| Thành phần | Trạng thái |
|---|---|
| `config/config.yaml`, `src/config/loader.py` | Hoàn thành, có test |
| `src/utils/geometry.py` (hình học vạch dừng) | Hoàn thành, có test |
| `src/traffic_light/` (HSV + bộ lọc làm mượt) | Hoàn thành, có test |
| `src/tracker/` (quỹ đạo + bắt lỗi vượt đèn đỏ) | Hoàn thành, có test |
| `src/detector/` (YOLOv8n + ByteTrack, YOLOv8n-plate) | Chưa viết |
| `src/ocr/` (CLAHE, PaddleOCR, Regex biển số) | Chưa viết |
| `src/storage/` (ảnh bằng chứng, CSV, SQLite) | Chưa viết |
| `src/pipeline.py`, `src/main.py` | Chưa viết |
| `src/utils/calibrate.py` (chọn vạch dừng / ROI bằng chuột) | Chưa viết |
| `src/dashboard/app.py` (Streamlit) | Chưa viết |

Hiện tại bạn **chạy được bước cài đặt và bộ unit test** (mục 1–3). Các lệnh chạy hệ thống đầy đủ
ở mục 5–7 sẽ dùng được sau khi các module "Chưa viết" ở trên hoàn thành; chúng được ghi sẵn ở đây
để làm tài liệu thống nhất.

---

## 1. Yêu cầu hệ thống

- Python **3.10 hoặc 3.11** (khuyến nghị; PaddlePaddle 2.6.1 hỗ trợ ổn định các bản này).
- Hệ điều hành: Windows 10/11, Ubuntu 20.04+ hoặc macOS.
- RAM tối thiểu 8GB. Ổ cứng trống khoảng 4GB (PyTorch, Paddle và các model).
- GPU là tùy chọn. Nếu có GPU NVIDIA thì VRAM 4GB là đủ.
- Kết nối Internet ở lần chạy đầu để tải model (YOLOv8n, PaddleOCR).

Kiểm tra phiên bản Python:

```bash
python --version
```

---

## 2. Cài đặt

### Bước 1. Lấy mã nguồn và vào thư mục dự án

```bash
cd red_light_alpr
```

### Bước 2. Tạo môi trường ảo

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Nếu PowerShell báo lỗi chặn script, chạy một lần:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, sau đó kích hoạt lại.

Sau khi kích hoạt, đầu dòng lệnh sẽ có chữ `(.venv)`.

### Bước 3. Cập nhật pip

```bash
python -m pip install --upgrade pip
```

### Bước 4. Cài PyTorch (chọn một trong hai)

**Máy chỉ có CPU** (nhẹ hơn, nên dùng nếu không có card NVIDIA):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**Máy có GPU NVIDIA:** vào https://pytorch.org/get-started/locally/ chọn đúng phiên bản CUDA của
máy và dùng lệnh cài mà trang đó đưa ra. Sau đó đặt `device: "cuda:0"` trong `config/config.yaml`.

### Bước 5. Cài các thư viện còn lại

```bash
pip install -r requirements.txt
```

Lưu ý: `requirements.txt` ghim `numpy<2`, `paddlepaddle==2.6.1`, `paddleocr==2.7.3`. Đây là tổ hợp
tương thích với nhau. Đừng nâng riêng lẻ các gói này, vì PaddleOCR 3.x có API khác
(`predict()` thay cho `ocr()`) và code của dự án viết cho bản 2.7.3.

Nếu máy có GPU và muốn OCR chạy GPU, thay `paddlepaddle==2.6.1` bằng bản `paddlepaddle-gpu`
tương ứng CUDA, rồi đặt `ocr.use_gpu: true`. Với máy trung bình, để OCR chạy CPU là đủ vì
chỉ OCR các xe vi phạm.

### Bước 6. Kiểm tra cài đặt

```bash
python -c "import cv2, numpy, yaml, torch, ultralytics; print('OpenCV', cv2.__version__); print('Torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "from paddleocr import PaddleOCR; print('PaddleOCR OK')"
```

Cả hai lệnh phải in ra kết quả mà không có lỗi.

---

## 3. Chạy kiểm thử (dùng được ngay)

```bash
python -m pytest -q
```

Kết quả mong đợi: `54 passed`. Các test dùng ảnh tổng hợp và quỹ đạo mô phỏng, không cần video
hay model, nên chạy được ngay sau khi cài xong. Chạy riêng từng nhóm:

```bash
python -m pytest tests/test_geometry.py -v            # hình học vạch dừng
python -m pytest tests/test_traffic_light.py -v       # HSV + bộ lọc đèn
python -m pytest tests/test_violation_checker.py -v   # logic bắt lỗi
python -m pytest tests/test_config_loader.py -v       # đọc/kiểm tra config
```

---

## 4. Chuẩn bị dữ liệu và model

### Video đầu vào

Đặt video vào `data/videos/`, ví dụ `data/videos/sample.mp4`, rồi sửa `input.source` trong
`config/config.yaml`. Nguồn khác được hỗ trợ: `0` (webcam) hoặc `"rtsp://..."`.

Nên chọn video có camera cố định, nhìn rõ đèn tín hiệu và vạch dừng. Camera rung hoặc di chuyển
sẽ làm vạch dừng ảo bị lệch.

### Model

| File | Cách có được |
|---|---|
| `models/yolov8n.pt` | Ultralytics tự tải về ở lần chạy đầu khi gọi `YOLO("yolov8n.pt")`; có thể đặt sẵn vào `models/` |
| `models/yolov8n_plate.pt` | Model phát hiện biển số. Đây **không phải** model chính thức của Ultralytics, bạn cần tự huấn luyện hoặc dùng model biển số đã có, rồi đặt vào `models/` |
| PaddleOCR (det + rec) | Tự tải ở lần chạy đầu, lưu trong thư mục cache của người dùng (`~/.paddleocr`) |

---

## 5. Hiệu chỉnh `config/config.yaml` theo video của bạn

Đây là bước quyết định độ chính xác. Mọi tọa độ tính bằng pixel trên khung hình có kích thước
`input.reference_size`. Nếu video của bạn không phải 1280x720, hãy đặt `reference_size` đúng bằng
kích thước khung mà bạn đo tọa độ; hệ thống tự scale khi resize.

Các mục cần chỉnh:

1. **`input.reference_size`**: kích thước (rộng, cao) của frame khi bạn lấy tọa độ.
2. **`traffic_light.roi`**: `[x1, y1, x2, y2]` ôm sát cụm đèn. Cắt càng gọn càng ít nhiễu.
3. **`stop_line.point_a`, `point_b`**: hai đầu mút vạch dừng, đặt dọc theo vạch dừng thật trên đường.
4. **`stop_line.violation_direction`**: chiều xe vượt vạch.
   - Tính `side(P) = (Bx−Ax)(Py−Ay) − (By−Ay)(Px−Ax)`.
   - Với vạch nằm ngang và xe đi từ dưới lên trên ảnh thì phía dưới vạch có `side > 0`,
     xe đi sang phía `side < 0` nên dùng `positive_to_negative`.
   - Nếu hệ thống không bắt xe nào hoặc bắt nhầm xe đi ngược chiều, hãy đổi sang
     `negative_to_positive`.
5. **`traffic_light.hsv`**: ngưỡng màu. Nếu đèn bị nhận sai (đặc biệt vàng/đỏ ban đêm), chỉnh
   `H/S/V` hoặc `min_brightness_v`, `min_pixel_ratio`.
6. **`vehicle_detector.conf`, `imgsz`, `input.vid_stride`**: giảm `imgsz` (480) và tăng `vid_stride`
   (2–3) nếu chạy CPU bị chậm.

Công cụ hỗ trợ lấy tọa độ bằng chuột sẽ là `python -m src.utils.calibrate --source <video>`
(chưa viết). Trong lúc chờ, bạn có thể mở một frame bằng bất kỳ trình xem ảnh nào hiển thị tọa độ
con trỏ (hoặc Paint trên Windows) để đọc tọa độ pixel.

---

## 6. Chạy hệ thống (sau khi các module còn lại hoàn thành)

> Các lệnh dưới đây là giao diện dự kiến. Chúng **chưa chạy được** ở phiên bản hiện tại.

Chạy trên video với cấu hình mặc định:

```bash
python -m src.main --config config/config.yaml
```

Chạy với video khác, không hiện cửa sổ:

```bash
python -m src.main --config config/config.yaml --source data/videos/video2.mp4 --no-display
```

Trong cửa sổ hiển thị: nhấn `q` để thoát, `p` để tạm dừng.

Đầu ra:

```text
outputs/
├── evidence/YYYY-MM-DD/full/    # ảnh toàn cảnh, có vẽ vạch dừng, khung xe vi phạm, trạng thái đèn
├── evidence/YYYY-MM-DD/plates/  # ảnh crop biển số
├── logs/violations.csv          # nhật ký vi phạm
├── logs/system.log
├── violations.db                # SQLite
└── result.mp4                   # video đã chú thích (nếu bật save_annotated_video)
```

---

## 7. Dashboard Streamlit (dự kiến)

```bash
streamlit run src/dashboard/app.py
```

Mở trình duyệt tại http://localhost:8501 để xem danh sách vi phạm, ảnh bằng chứng, biển số và
thống kê theo thời gian.

---

## 8. Cấu trúc thư mục

```text
red_light_alpr/
├── config/config.yaml
├── models/                  # trọng số .pt (không commit lên git)
├── data/videos/             # video đầu vào
├── outputs/                 # kết quả: bằng chứng, log, DB
├── src/
│   ├── config/loader.py     # đọc & kiểm tra cấu hình
│   ├── detector/            # YOLOv8n xe + YOLOv8n-plate        (chưa viết)
│   ├── tracker/             # quỹ đạo + bắt lỗi vượt đèn đỏ
│   ├── traffic_light/       # HSV classifier + bộ lọc làm mượt
│   ├── ocr/                 # CLAHE + PaddleOCR + Regex          (chưa viết)
│   ├── storage/             # ảnh bằng chứng, CSV, SQLite        (chưa viết)
│   ├── utils/geometry.py    # hình học vạch dừng
│   ├── dashboard/           # Streamlit                          (chưa viết)
│   ├── pipeline.py          # điều phối luồng xử lý              (chưa viết)
│   └── main.py              # điểm vào CLI                       (chưa viết)
└── tests/                   # 54 unit test
```

---

## 9. Cách hệ thống bắt lỗi vượt đèn đỏ (tóm tắt)

Một xe bị ghi vi phạm khi **tất cả** điều kiện sau cùng thỏa:

1. Đèn đang **ĐỎ** (hoặc VÀNG nếu bật `violation_on_yellow`). Đèn không xác định thì không bao giờ vi phạm.
2. Đoạn nối điểm tiếp đất ở frame trước và frame hiện tại (tâm cạnh dưới của bounding box) **cắt đoạn vạch dừng AB** theo đúng `violation_direction`.
3. Xe được theo dõi đủ lâu (`min_track_age`), có dịch chuyển thật (`min_move_px`) và từng ở phía trước vạch
   đủ xa (`min_approach_px`), nhằm loại xe đứng sát vạch bị rung bbox.
4. Xe chưa bị ghi vi phạm trước đó (mỗi `track_id` một lần).

---

## 10. Xử lý sự cố thường gặp

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Chạy lệnh từ thư mục gốc `red_light_alpr/` và dùng `python -m ...` |
| `ConfigError: ...` khi khởi động | Sai giá trị trong `config.yaml`; thông báo lỗi nêu rõ trường nào |
| Lỗi liên quan NumPy 2.x khi import Paddle | Cài lại đúng: `pip install "numpy<2"` |
| Lỗi tải model PaddleOCR / YOLO | Kiểm tra Internet; chạy lại để tải tiếp. Có thể tải model thủ công và trỏ `det_model_dir`, `rec_model_dir` |
| Chạy chậm trên CPU | Giảm `vehicle_detector.imgsz` xuống 480, tăng `input.vid_stride` lên 2–3, giảm `input.resize_width` |
| `CUDA out of memory` | Đặt `device: "cpu"`, hoặc giảm `imgsz`, hoặc bật `half: true` (chỉ GPU) |
| Không bắt được xe nào dù có xe vượt đèn đỏ | Kiểm tra `violation_direction`, vị trí vạch dừng, và `traffic_light.roi` có nhận ra RED không |
| Bắt nhầm xe không vượt đèn | Tăng `min_track_age`, `min_approach_px`; kiểm tra đèn bị nhận sai trạng thái |
| Đèn bị nhận sai màu | Chỉnh `traffic_light.hsv`, `min_brightness_v`; tăng `smooth_window` nếu bị nhấp nháy |
| `tests` báo lỗi `FileNotFoundError: config/config.yaml` | Chạy `pytest` từ thư mục gốc dự án, không chạy từ trong `tests/` |

---

## 11. Giới hạn đã biết

- Hệ thống giả định **camera cố định**. Nếu camera dịch chuyển, phải hiệu chỉnh lại vạch dừng và ROI.
- Ngưỡng HSV mặc định chỉ là điểm khởi đầu, cần chỉnh theo từng video và điều kiện ánh sáng.
- `min_move_px` và `min_approach_px` tính bằng pixel của khung đã scale; nếu đổi độ phân giải
  lớn, nên xem lại các giá trị này.
- Kết quả OCR phụ thuộc chất lượng ảnh biển số. Biển mờ, nghiêng nhiều hoặc quá nhỏ sẽ đọc kém.
