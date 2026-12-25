# DACS_NHOM5 — Hệ thống Phát hiện DeepFake Chân dung Tích hợp Deep Learning

> **Đồ án Cơ sở (DACS) — Khoa Công nghệ Thông tin, Đại học Công nghệ TP.HCM (HUTECH)**  
> **Nhóm thực hiện:** Nhóm 5 — Nguyễn Nam Trường, Ngô Nguyễn Việt Thắng  
> **Giảng viên hướng dẫn:** Đinh Phương Nam

---

## Liên kết & Tài nguyên

- **Video Demo:** [YouTube Demo](https://youtu.be/EL79QsjmmcU)
- **Thư mục trọng số (Weights):** [Google Drive](https://drive.google.com/drive/folders/1E04YsyAp2FqAppm_plMPQISIhM4JItUH?usp=sharing)

---

## 1. Giới thiệu & Phạm vi bài toán

Hệ thống phát hiện khuôn mặt thật (**REAL**) và giả mạo (**FAKE / DEEPFAKE**) trên ứng dụng web đa chế độ, phục vụ cả kiểm tra ngoại tuyến lẫn giám sát cuộc gọi video:

- **Ảnh tĩnh:** `.jpg`, `.jpeg`, `.png`, `.webp`
- **Video tải lên:** `.mp4`, `.avi`, `.mov`
- **Cuộc gọi video thời gian thực (WebRTC):** Hỗ trợ luồng trực tiếp qua STUN (`stun.l.google.com:19302`) với cơ chế lọc nhiễu và ổn định nhãn.

Mô hình triển khai chính là **ResNet50 (PyTorch)**, đối chứng song song với **ConvNeXt-Tiny (PyTorch)** và **MobileNetV2 (TensorFlow/Keras)**.

---

## 2. Kiến trúc hệ thống & Xử lý tín hiệu

- **Tiền xử lý & Dò mặt (OpenCV):** Dò khuôn mặt lớn nhất bằng **Haar Cascade**, mở rộng biên (+20% cho ảnh/video tĩnh, +15% cho WebRTC), chuẩn hóa `224×224` (RGB) theo phân phối ImageNet.
- **Tối ưu luồng WebRTC:** Lọc khung hình nhòe theo phương sai **Laplacian** (`< 4.0`), cân bằng sáng **YCrCb**, phát hiện ảnh tĩnh/chia sẻ màn hình qua sai khác ảnh xám `128×128` (`Diff < 1.6`).
- **Hậu xử lý & Ghi log:** Cửa sổ trượt **9 khung hình** kết hợp **Strict Majority Voting** để hạn chế nháy trạng thái (`REAL`, `FAKE - DEEPFAKE`, `STATIC IMAGE (SCREEN SHARE)`, `NO FACE DETECTED`), kèm theo dõi `Proc FPS`, `Stream FPS`, `Latency`, `Prob`, `Diff`.

---

## 3. Tổng hợp thực nghiệm (Tập Test 23.016 mẫu)

Đánh giá độc lập trên **23.016 mẫu** (`11.292` Fake, `11.724` Real) sau huấn luyện 2 giai đoạn (*Warm-up Head* → *Fine-tuning toàn mạng*):

| Mô hình | Framework | Test Accuracy | Vai trò |
| :--- | :--- | :---: | :--- |
| **ResNet50** | PyTorch | **98,24%** | Triển khai chính cho ảnh, video và WebRTC |
| **ConvNeXt-Tiny** | PyTorch | **99,24%** | Đối chứng độ chính xác cao |
| **MobileNetV2** | TensorFlow/Keras | **88,53%** | Đối chứng mô hình gọn nhẹ |

---

## 4. Cấu trúc thư mục dự án

```text
deepfake_project/
├── apps/
│   ├── app_resnet50_webrtc.py
│   ├── app_resnet50.py
│   ├── app_videocall_convnext_tiny.py
│   ├── app_videocall.py
│   └── app.py
├── training/
│   ├── train_resnet50.py
│   ├── train_ConvNeXt-Tiny.py
│   └── train.py
├── evaluation/
│   ├── eval_test_pytorch.py
│   └── eval_test.py
├── configs/
│   ├── class_indices_resnet.json
│   ├── class_indices_convnext.json
│   ├── class_indices.json
│   └── deploy.prototxt
├── weights/
│   ├── face_detection_yunet_2023mar.onnx
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── nhat-ky/
└── README.md
## 5. Hướng dẫn cài đặt & Vận hành

### Bước 1: Kích hoạt môi trường ảo và cài đặt thư viện

```text
Mở terminal tại thư mục gốc của dự án (deepfake_project):
venv\Scripts\activate
pip install -r requirements.txt
```

### Bước 2: Tải và đặt đúng vị trí file trọng số

```text
1. Tải trọng số từ Google Drive: [https://drive.google.com/drive/folders/1E04YsyAp2FqAppm_plMPQISIhM4JItUH?usp=sharing](https://drive.google.com/drive/folders/1E04YsyAp2FqAppm_plMPQISIhM4JItUH?usp=sharing)
2. Đặt các file trọng số (.pth / .h5 / .onnx / .caffemodel) vào weights/ hoặc thư mục gốc khớp với cấu hình trong code.
```

### Bước 3: Huấn luyện mô hình chính ResNet50 (PyTorch)

```bash
python training/train_resnet50.py
```

### Bước 4: Huấn luyện các mô hình đối chứng (ConvNeXt-Tiny & MobileNetV2)

```bash
python training/train_ConvNeXt-Tiny.py
python training/train.py
```

### Bước 5: Đánh giá độc lập các mô hình trên tập Test (ResNet50, ConvNeXt-Tiny & MobileNetV2)

```bash
python evaluation/eval_test_ResNet50.py
python evaluation/eval_test_convnext_tiny.py
python evaluation/eval_test_MobileNetV2.py
```

### Bước 6: Khởi chạy ứng dụng chính ResNet50 (PyTorch)

```bash
streamlit run apps/app_resnet50_webrtc.py --server.enableCORS=false --server.enableXsrfProtection=false
streamlit run apps/app_resnet50.py --server.enableCORS=false --server.enableXsrfProtection=false
```

### Bước 7: Khởi chạy các phiên bản ứng dụng đối chứng (ConvNeXt-Tiny & MobileNetV2)

```bash
streamlit run apps/app_videocall_convnext_tiny.py --server.enableCORS=false --server.enableXsrfProtection=false
streamlit run apps/app_videocall.py --server.enableCORS=false --server.enableXsrfProtection=false
streamlit run apps/app.py --server.enableCORS=false --server.enableXsrfProtection=false
```

---

## 6. Nhật ký tiến độ

Báo cáo tuần (bao gồm hoàn thiện báo cáo và bộ slide 4 phần ở Tuần 10) nằm trong thư mục [`nhat-ky/`](./nhat-ky).
