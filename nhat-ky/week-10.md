# BÁO CÁO TIẾN ĐỘ ĐỒ ÁN CƠ SỞ – TUẦN 10

- **Đề tài:** Hệ thống phát hiện DeepFake chân dung tích hợp Deep Learning
- **Nhóm thực hiện:** Nhóm 5 – Nguyễn Nam Trường, Ngô Nguyễn Việt Thắng
- **Giảng viên hướng dẫn:** Đinh Phương Nam
- **Nội dung trọng tâm:** Rà soát hoàn thiện báo cáo và thiết kế bộ slide thuyết trình (4 phần)

---

## 1. Công việc đã thực hiện trong Tuần 10

- **Hoàn thiện tài liệu báo cáo (tiếp nối bản thảo Tuần 9):**
  - Rà soát định dạng, sửa lỗi trình bày và đối chiếu thống nhất toàn bộ số liệu thực nghiệm cùng thông số kỹ thuật với mã nguồn thực tế (`app_resnet50_webrtc.py`) trước khi chốt bản nộp.
- **Thiết kế và hoàn thiện bộ slide thuyết trình (gồm 4 phần chính):**
  <img width="975" height="446" alt="image" src="https://github.com/user-attachments/assets/dcc9769a-a0b0-4e02-ba32-9a81a104ef16" />

  - **Phần 1 – Tổng quan đề tài:** Trình bày bài toán đặt vấn đề về rủi ro DeepFake chân dung, mục tiêu nghiên cứu và phạm vi ứng dụng trên 3 dạng đầu vào (ảnh tĩnh, video, luồng gọi video WebRTC).
  - **Phần 2 – Cơ sở lý thuyết & Kiến trúc mô hình:** Tóm lược nguồn dữ liệu, quy trình tiền xử lý khuôn mặt (`Haar Cascade`, chuẩn hóa `224x224`), nguyên lý trích xuất đặc trưng CNN và đối chiếu 3 kiến trúc (`ResNet50`, `MobileNetV2`, `ConvNeXt-Tiny`).
  - **Phần 3 – Thực nghiệm, Đánh giá & Triển khai hệ thống:** Trình bày kết quả huấn luyện – kiểm thử trên `23.016` mẫu, lý do chọn `ResNet50`, sơ đồ kiến trúc hệ thống 3 tầng, luồng xử lý 7 bước trên WebRTC cùng minh họa giao diện thực tế (`REAL`, `FAKE`, `STATIC IMAGE`, `NO FACE DETECTED` và bảng lịch sử cảnh báo).
  - **Phần 4 – Kết luận, Hạn chế & Hướng phát triển:** Tổng kết các mục tiêu đạt được, phân tích thẳng thắn các hạn chế về lệch miền dữ liệu/phần cứng và đề xuất hướng nâng cấp trong tương lai.

---

## 2. Tổng hợp kết quả Tuần 10

| Hạng mục | Kết quả hoàn thiện | Trạng thái |
| :--- | :--- | :--- |
| **Báo cáo tổng kết đồ án** | Rà soát, hiệu chỉnh hoàn tất từ bản thảo Tuần 9, đảm bảo khớp 100% thông số code | **Hoàn thành** |
| **Bộ slide thuyết trình** | Hoàn thiện đầy đủ 4 phần (22 trang), bổ sung sơ đồ luồng xử lý và ảnh demo trực quan | **Hoàn thành** |
