# BÁO CÁO TIẾN ĐỘ ĐỒ ÁN CƠ SỞ — TUẦN 9

* **Tên đề tài:** Hệ thống phát hiện DeepFake chân dung tích hợp DeepLearning
* **Giảng viên hướng dẫn:** ThS. Đinh Phương Nam
* **Nhóm thực hiện:**
  1. **Nguyễn Nam Trường** — Lớp: 22DTHA1 — MSSV: 2280603491
  2. **Ngô Nguyễn Việt Thắng** — Lớp: 22DTHA2 — MSSV: 2280602996
* **Nội dung trọng tâm tuần 9:** Tổng hợp số liệu thực nghiệm, viết và hoàn thiện toàn văn quyển báo cáo đồ án cơ sở (5 chương), rà soát định dạng và chuẩn bị danh mục tài liệu tham khảo.

---

## 1. Tổng hợp công việc đã hoàn thành trong Tuần 9
** Link Báo Cáo: https://drive.google.com/drive/folders/1vE3kNCjSpi11DzyCFCw_APXLSr3ekka2?usp=drive_link
* **Hoàn thiện cấu trúc và nội dung 5 chương của báo cáo:**

  * **Chương 1 (Tổng quan):** Trình bày bối cảnh thực tế của vấn đề giả mạo DeepFake, xác định mục tiêu tổng quát, 7 mục tiêu cụ thể, phạm vi nghiên cứu và ý nghĩa thực tiễn.
  * **Chương 2 (Cơ sở lý thuyết):** Hệ thống hóa cơ sở xử lý ảnh số, nguồn dữ liệu (`real_vs_fake`, `real_and_fake_face`, mẫu tự thu thập), thuật toán dò mặt Haar Cascade, các bước tiền xử lý/lọc nhòe/cân bằng sáng/đo biến động khung hình (`Diff`), kiến trúc mô hình chính `ResNet50` và hai mô hình đối chứng `MobileNetV2`, `ConvNeXt-Tiny`.
  * **Chương 3 (Thiết kế và phương pháp xây dựng hệ thống):** Mô tả kiến trúc phân tầng, luồng xử lý kiểm tra ảnh tĩnh, video tải lên và giám sát cuộc gọi video thời gian thực qua WebRTC (`SENDONLY` / `SENDRECV`), cơ chế gộp cửa sổ khung hình, giữ trạng thái chống nháy, phát hiện ảnh tĩnh chia sẻ màn hình và tối ưu hiệu năng.
  * **Chương 4 (Kết quả thực nghiệm):** Tổng hợp cấu hình môi trường thực nghiệm (CPU Intel Core i5, RAM 16 GB, GPU NVIDIA GeForce MX350), quá trình huấn luyện hai giai đoạn của 3 mô hình, đối chiếu kết quả trên tập thử nghiệm 23.016 mẫu (`ConvNeXt-Tiny`: 99,24% tại `th = 0.43`; `ResNet50`: 98,24%; `MobileNetV2`: 88,53%), minh chứng giao diện thực tế và phân tích các trường hợp lỗi `FP` / `FN`.
  * **Chương 5 (Kết luận và định hướng phát triển):** Đánh giá mức độ đáp ứng mục tiêu đề tài, nêu rõ các hạn chế hiện tại và đề xuất hướng phát triển tiếp theo.
* **Hoàn thiện hệ thống hình ảnh, bảng biểu và danh mục:**
  * Bổ sung đầy đủ 19 hình minh họa (sơ đồ kiến trúc, biểu đồ hội tụ huấn luyện, ma trận nhầm lẫn đối chiếu 3 mô hình, ảnh chụp thực nghiệm giao diện ảnh/video và 4 trạng thái WebRTC) và 12 bảng tổng hợp số liệu.
  * Xây dựng bảng **Danh sách các từ viết tắt** (26 thuật ngữ chuyên ngành) và cập nhật tự động **Mục lục**, **Danh mục hình ảnh**, **Danh mục bảng biểu**.
<img width="1160" height="762" alt="{BF9651F1-9A46-4229-9085-289FCE144C52}" src="https://github.com/user-attachments/assets/a4690fb8-7346-406c-b38f-cdac214cb27a" />
| | |
| :---: | :---: |
| <img width="420" alt="{6ED0F02C-2FDC-472A-80C0-944912F8EB2E}" src="https://github.com/user-attachments/assets/c7a71ad8-eb3f-425b-b9a5-7cb456c0efd8" /> | <img width="430" alt="{1DD0D362-B9C9-463B-9A7D-6B0DCDA10674}" src="https://github.com/user-attachments/assets/0e495b3b-1df7-475a-a75f-e6317f33b870" /> |
---

## 2. Phân chia công việc chi tiết trong Tuần 9

| STT | Thành viên thực hiện | Nhiệm vụ đảm nhận trong Tuần 9 | Kết quả đầu ra | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Nguyễn Nam Trường** *(2280603491)* | - Viết **Chương 3** (Thiết kế hệ thống, luồng xử lý ảnh/video/WebRTC, cơ chế chống nháy, phát hiện ảnh tĩnh & tối ưu hiệu năng) và **Chương 4** (Kết quả huấn luyện, đối chiếu 3 mô hình trên 23.016 mẫu, thực nghiệm giao diện và phân tích lỗi).<br>- Chụp ảnh thực nghiệm giao diện WebRTC, làm nét ma trận nhầm lẫn và tổng hợp số liệu các bảng đối chiếu. | Toàn bộ nội dung Chương 3, Chương 4 và bộ hình/bảng số liệu thực nghiệm | Hoàn thành |
| **2** | **Ngô Nguyễn Việt Thắng** *(2280602996)* | - Viết **Lời mở đầu**, **Lời cảm ơn**, **Chương 1** (Tổng quan, đặt vấn đề, mục tiêu, phạm vi), **Chương 2** (Cơ sở lý thuyết CNN, Haar Cascade, tiền xử lý, kiến trúc 3 mô hình) và **Chương 5** (Kết luận, hạn chế, hướng phát triển).<br>- Lập bảng **Danh sách các từ viết tắt**, chuẩn hóa sơ đồ lý thuyết và rà soát chính tả, định dạng văn bản. | Nội dung Chương 1, Chương 2, Chương 5, bảng từ viết tắt và bố cục mở đầu | Hoàn thành |
| **3** | **Cả hai thành viên** | - Ghép nối toàn bộ các chương vào bản báo cáo chung, kiểm tra tính thống nhất của số liệu giữa văn bản, bảng biểu và hình ảnh.<br>- Cập nhật mục lục tự động và hoàn thiện danh mục **Tài liệu tham khảo**. | Bản báo cáo hoàn chỉnh sẵn sàng nộp và chuẩn bị slide bảo vệ | Đang rà soát cuối |

---

## 3. Kế hoạch công việc tiếp theo (Tuần 10)

* Rà soát lần cuối các lỗi định dạng nhỏ (công thức toán học, số thứ tự bảng biểu, chú thích hình ảnh) và chốt danh mục **Tài liệu tham khảo**.
* Thiết kế bộ slide thuyết trình (khoảng 18 slide) bám sát 5 chương của báo cáo và phân công phần trình bày, chạy thử kịch bản demo trực tiếp phục vụ buổi bảo vệ đồ án cơ sở.
