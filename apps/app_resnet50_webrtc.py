import os
import time
import threading
from datetime import datetime
import cv2
import numpy as np
import streamlit as st
from collections import deque

import torch
import torch.nn as nn
import torchvision.models as models

from streamlit_webrtc import (
    RTCConfiguration,
    VideoHTMLAttributes,
    WebRtcMode,
    webrtc_streamer,
)

import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. CẤU HÌNH CÂN BẰNG & PHÁT HIỆN ẢNH TĨNH TRAO MÀN HÌNH
# ---------------------------------------------------------
FRAME_WINDOW_SIZE = 9        # Cửa sổ 9 frame: đủ mượt cho REAL, phản ứng nhanh hơn khi FAKE
DECISION_THRESHOLD = 0.48    # Nâng nhẹ lên 0.48 để tăng độ nhạy bắt FAKE
FAST_FAKE_THRESHOLD = 0.38   # Rớt sâu dưới 0.38 thì chốt FAKE ngay không chờ tỷ lệ
MIN_FAKE_RATIO = 0.45        # >= 45% frame trong cửa sổ dưới ngưỡng là chuyển sang FAKE
FAKE_CONFIRM_SECONDS = 2.0   # Phải nhận diện FAKE liên tục tối thiểu bao nhiêu giây mới lưu vào lịch sử
FAKE_LOG_INTERVAL_SECONDS = 3.0  # Sau khi xác nhận FAKE, cứ mỗi bao nhiêu giây thì ghi tiếp 1 dòng lịch sử
MAX_HOLD_FRAMES = 4          # Giữ khung mặt & trạng thái cũ tối đa 4 frame khi rớt/nhòe tạm thời
BLUR_VAR_THRESHOLD = 4.0     # Chỉ lọc khi thực sự nhòe nặng
ENABLE_HIST_EQ = True        # Bật/tắt cân bằng sáng OpenCV trên kênh Y
DETECT_SCALE = 0.5           # Tỷ lệ thu nhỏ ảnh gray khi dò khuôn mặt
INFERENCE_STRIDE = 1         # 1 = chạy ResNet50 mỗi frame có mặt; 2 = chạy mỗi 2 frame
USE_FP16_CUDA = True         # Dùng float16 trên CUDA nếu có
SHOW_METRICS = True          # Hiển thị thanh thông số FPS/Latency/Prob
MAX_HISTORY_LOGS = 100       # Số bản ghi lịch sử tối đa lưu trong bộ nhớ

# Cấu hình phát hiện ảnh tĩnh / trao màn hình 1 tấm ảnh
STATIC_DIFF_THRESHOLD = 1.6      # Sai khác trung bình pixel (0-255) dưới ngưỡng này coi là gần như đứng yên
STATIC_MIN_CONSEC_FRAMES = 10    # Số frame liên tiếp gần như bất động để kết luận đang trao màn hình ảnh tĩnh
STATIC_WINDOW_SIZE = 12          # Cửa sổ đánh giá độ biến động khung hình

ALERT_STATUS_KEYS = {"FAKE", "STATIC_IMAGE", "NO FACE DETECTED", "WARNING: MOVING TOO FAST"}

state_lock = threading.Lock()
prediction_history = deque(maxlen=FRAME_WINDOW_SIZE)
motion_history = deque(maxlen=STATIC_WINDOW_SIZE)
latency_history = deque(maxlen=30)
detection_logs = deque(maxlen=MAX_HISTORY_LOGS)
last_logged_status = None
fake_streak_start_time = None
last_fake_log_time = None
prev_gray_face = None
static_streak = 0
last_frame_time = None
frame_counter = 0
last_render_state = None     # Lưu (label, color)
last_face_box = None         # Lưu (x1, y1, x2, y2) gần nhất
last_avg_prob = None
last_motion_diff = None
missing_streak = 0           # Đếm số frame liên tiếp không có mặt hợp lệ

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224

MEAN_TENSOR = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
STD_TENSOR = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

def append_detection_log(status_key, label_text, prob_val, diff_val):
    """Ghi lịch sử khi phát hiện bất thường; riêng FAKE cần giữ đủ FAKE_CONFIRM_SECONDS rồi tiếp tục ghi định kỳ"""
    global last_logged_status, fake_streak_start_time, last_fake_log_time
    now_ts = time.perf_counter()

    if status_key == "FAKE":
        if fake_streak_start_time is None:
            fake_streak_start_time = now_ts
            last_fake_log_time = None
            return

        if (now_ts - fake_streak_start_time) < FAKE_CONFIRM_SECONDS:
            return

        # Đã xác nhận FAKE liên tục đủ thời gian: ghi lần đầu hoặc tiếp tục ghi sau mỗi FAKE_LOG_INTERVAL_SECONDS
        if last_fake_log_time is not None and (now_ts - last_fake_log_time) < FAKE_LOG_INTERVAL_SECONDS:
            return

        last_fake_log_time = now_ts
        last_logged_status = "FAKE"
        detection_logs.appendleft({
            "Thời gian": datetime.now().strftime("%H:%M:%S"),
            "Trạng thái": label_text,
            "Prob": f"{prob_val:.2f}" if prob_val is not None else "N/A",
            "Diff": f"{diff_val:.2f}" if diff_val is not None else "N/A",
        })
        return

    fake_streak_start_time = None
    last_fake_log_time = None

    if status_key not in ALERT_STATUS_KEYS:
        last_logged_status = status_key
        return
    if status_key == last_logged_status:
        return

    last_logged_status = status_key
    detection_logs.appendleft({
        "Thời gian": datetime.now().strftime("%H:%M:%S"),
        "Trạng thái": label_text,
        "Prob": f"{prob_val:.2f}" if prob_val is not None else "N/A",
        "Diff": f"{diff_val:.2f}" if diff_val is not None else "N/A",
    })

# ---------------------------------------------------------
# 2. ĐỊNH NGHĨA MÔ HÌNH & TẢI TRỌNG SỐ
# ---------------------------------------------------------
class ResNet50Deepfake(nn.Module):
    def __init__(self):
        super(ResNet50Deepfake, self).__init__()
        self.base_model = models.resnet50(weights=None)
        num_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.base_model(x)

@st.cache_resource
def load_resnet50_model():
    model_path = 'best_resnet50_model_torch.pth'
    if not os.path.exists(model_path):
        return None

    m = ResNet50Deepfake().to(device)
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)
    m.load_state_dict(state_dict)
    m.eval()
    return m

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def extract_face(image_rgb):
    """Trích xuất khuôn mặt (dò trên ảnh thu nhỏ), cân bằng sáng và lọc nhòe nặng"""
    H, W, _ = image_rgb.shape
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    scale = DETECT_SCALE if 0.25 <= DETECT_SCALE < 1.0 else 1.0
    if scale < 1.0:
        small_w = max(160, int(W * scale))
        small_h = max(120, int(H * scale))
        gray_detect = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        inv_x = W / float(small_w)
        inv_y = H / float(small_h)
    else:
        gray_detect = gray
        inv_x = 1.0
        inv_y = 1.0

    faces = face_cascade.detectMultiScale(
        gray_detect, scaleFactor=1.15, minNeighbors=4, minSize=(30, 30)
    )

    if len(faces) > 0:
        (sx, sy, sw, sh) = max(faces, key=lambda f: f[2] * f[3])
        x = int(sx * inv_x)
        y = int(sy * inv_y)
        w = int(sw * inv_x)
        h = int(sh * inv_y)

        padding_x = int(w * 0.15)
        padding_y = int(h * 0.15)

        x1 = max(0, x - padding_x)
        y1 = max(0, y - padding_y)
        x2 = min(W, x + w + padding_x)
        y2 = min(H, y + h + padding_y)

        cropped_face = image_rgb[y1:y2, x1:x2]

        if cropped_face.size > 0:
            face_gray = cv2.cvtColor(cropped_face, cv2.COLOR_RGB2GRAY)
            laplacian_var = cv2.Laplacian(face_gray, cv2.CV_64F).var()

            if laplacian_var < BLUR_VAR_THRESHOLD:
                return cropped_face, (x1, y1, x2, y2), False, True

            if ENABLE_HIST_EQ:
                ycrcb = cv2.cvtColor(cropped_face, cv2.COLOR_RGB2YCrCb)
                ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
                balanced_face = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
                return balanced_face, (x1, y1, x2, y2), True, False

            return cropped_face, (x1, y1, x2, y2), True, False

    return image_rgb, (0, 0, W, H), False, False

def preprocess_face_tensor(face_rgb):
    """Chuyển trực tiếp mảng RGB (NumPy) sang Tensor 224x224 đã chuẩn hóa"""
    resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).to(device=device, dtype=torch.float32)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor = (tensor - MEAN_TENSOR) / STD_TENSOR
    return tensor

def compute_static_image_score(face_rgb):
    """Đo mức độ đứng yên bất thường qua các frame để nhận diện ảnh tĩnh trao màn hình"""
    global prev_gray_face, static_streak, last_motion_diff

    gray_norm = cv2.resize(
        cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY), (128, 128), interpolation=cv2.INTER_AREA
    ).astype(np.float32)

    if prev_gray_face is None:
        prev_gray_face = gray_norm
        static_streak = 0
        last_motion_diff = None
        return False, None

    diff = float(np.mean(np.abs(gray_norm - prev_gray_face)))
    prev_gray_face = gray_norm
    last_motion_diff = diff
    motion_history.append(diff)

    if diff < STATIC_DIFF_THRESHOLD:
        static_streak += 1
    else:
        static_streak = 0

    avg_motion = float(np.mean(motion_history)) if len(motion_history) > 0 else diff
    is_static_share = (
        static_streak >= STATIC_MIN_CONSEC_FRAMES
        and avg_motion < STATIC_DIFF_THRESHOLD * 1.15
    )
    return is_static_share, diff

model = load_resnet50_model()

# ---------------------------------------------------------
# 3. HÀM XỬ LÝ KHUNG HÌNH WEBRTC + ĐO FPS & LATENCY
# ---------------------------------------------------------
def process_video_frame(frame):
    global last_frame_time, frame_counter, last_render_state, last_face_box, last_avg_prob, missing_streak, prev_gray_face
    t_start = time.perf_counter()

    with state_lock:
        frame_counter += 1
        current_frame = frame_counter
        now = time.perf_counter()
        inst_fps = (1.0 / (now - last_frame_time)) if (last_frame_time is not None and now > last_frame_time) else 0.0
        last_frame_time = now

    img_bgr = frame.to_ndarray(format="bgr24")

    if model is not None:
        try:
            image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            face_np, (x1, y1, x2, y2), face_found, is_blurred = extract_face(image_rgb)

            if not face_found or is_blurred:
                with state_lock:
                    missing_streak += 1
                    streak = missing_streak
                    held_box = last_face_box
                    held_state = last_render_state

                if streak <= MAX_HOLD_FRAMES and held_state is not None:
                    label, color = held_state
                    if held_box is not None:
                        hx1, hy1, hx2, hy2 = held_box
                        cv2.rectangle(img_bgr, (hx1, hy1), (hx2, hy2), color, 2)
                    cv2.rectangle(img_bgr, (10, 10), (540, 65), (0, 0, 0), -1)
                    cv2.putText(
                        img_bgr, label, (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA
                    )
                else:
                    warning_text = "WARNING: MOVING TOO FAST" if is_blurred else "NO FACE DETECTED"
                    with state_lock:
                        prediction_history.clear()
                        motion_history.clear()
                        prev_gray_face = None
                        last_render_state = None
                        last_face_box = None
                        last_avg_prob = None
                        append_detection_log(warning_text, warning_text, None, last_motion_diff)

                    cv2.rectangle(img_bgr, (10, 10), (450, 65), (0, 140, 255), -1)
                    cv2.putText(
                        img_bgr, warning_text, (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
                    )
            else:
                with state_lock:
                    missing_streak = 0
                    last_face_box = (x1, y1, x2, y2)
                    is_static_image, cur_diff_val = compute_static_image_score(face_np)
                    prev_render = last_render_state

                if is_static_image:
                    label = "STATIC IMAGE (SCREEN SHARE)"
                    color = (0, 200, 255)
                    with state_lock:
                        last_render_state = (label, color)
                        append_detection_log("STATIC_IMAGE", label, last_avg_prob, cur_diff_val)

                    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
                    cv2.rectangle(img_bgr, (10, 10), (560, 68), (0, 0, 0), -1)
                    cv2.putText(
                        img_bgr, label, (20, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2, cv2.LINE_AA
                    )
                    cv2.putText(
                        img_bgr, "Phat hien anh tinh trao man hinh", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
                    )
                else:
                    stride = max(1, int(INFERENCE_STRIDE))
                    should_infer = (stride == 1) or (current_frame % stride == 0) or (prev_render is None)

                    if should_infer:
                        img_tensor = preprocess_face_tensor(face_np)

                        with torch.no_grad():
                            if USE_FP16_CUDA and device.type == "cuda":
                                with torch.amp.autocast("cuda", dtype=torch.float16):
                                    output = model(img_tensor).squeeze(1)
                            else:
                                output = model(img_tensor).squeeze(1)
                            raw_prob = float(torch.sigmoid(output.float()).item())

                        with state_lock:
                            prediction_history.append(raw_prob)
                            hist_list = list(prediction_history)
                            avg_prob = sum(hist_list) / len(hist_list)
                            fake_ratio = sum(1 for p in hist_list if p < DECISION_THRESHOLD) / len(hist_list)
                            last_avg_prob = avg_prob

                        is_fake = (
                            (avg_prob < FAST_FAKE_THRESHOLD)
                            or ((avg_prob < DECISION_THRESHOLD) and (fake_ratio >= MIN_FAKE_RATIO))
                        )

                        if is_fake:
                            confidence = max(0.0, min(1.0, 1.0 - avg_prob))
                            label = f"FAKE - DEEPFAKE ({confidence * 100:.1f}%)"
                            color = (0, 0, 255)
                            status_key = "FAKE"
                        else:
                            confidence = max(0.0, min(1.0, avg_prob))
                            label = f"REAL ({confidence * 100:.1f}%)"
                            color = (0, 255, 0)
                            status_key = "REAL"

                        with state_lock:
                            last_render_state = (label, color)
                            append_detection_log(status_key, label, avg_prob, last_motion_diff)
                    else:
                        with state_lock:
                            label, color = last_render_state

                    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
                    cv2.rectangle(img_bgr, (10, 10), (440, 65), (0, 0, 0), -1)
                    cv2.putText(
                        img_bgr, label, (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA
                    )

        except Exception:
            cv2.putText(
                img_bgr, "AI Processing Error", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
            )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    with state_lock:
        latency_history.append(elapsed_ms)
        lat_list = list(latency_history)
        cur_avg_prob = last_avg_prob
        cur_diff = last_motion_diff

    if SHOW_METRICS:
        avg_lat = sum(lat_list) / len(lat_list)
        proc_fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0
        prob_str = f"{cur_avg_prob:.2f}" if cur_avg_prob is not None else "N/A"
        diff_str = f"{cur_diff:.2f}" if cur_diff is not None else "N/A"
        metric_text = (
            f"Proc FPS: {proc_fps:.1f} | Stream FPS: {inst_fps:.1f} | "
            f"Lat: {avg_lat:.1f} ms | Prob: {prob_str} | Diff: {diff_str}"
        )
        cv2.rectangle(img_bgr, (10, 72), (740, 105), (30, 30, 30), -1)
        cv2.putText(
            img_bgr, metric_text, (16, 94),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2, cv2.LINE_AA
        )

    return frame.from_ndarray(img_bgr, format="bgr24")

# ---------------------------------------------------------
# 4. GIAO DIỆN STREAMLIT
# ---------------------------------------------------------
st.set_page_config(page_title="Giám sát Deepfake Video Call - ResNet50 PyTorch", layout="wide")
st.title("Hệ Thống Phát Hiện DeepFake Chân Dung ")

if model is not None:
    st.success("Đã kết nối mô hình ResNet50 PyTorch thành công!")
else:
    st.error("Không tìm thấy file trọng số `best_resnet50_model_torch.pth`!")

room_id = st.text_input("Nhập Mã Phòng Video Call:", "room_strict_voting")
st.write(f"Mã phòng hiện tại: **{room_id}**")

st.markdown("---")

role = st.radio(
    "Chọn vai trò cho Tab này:",
    ("Người phát (Sender / Kẻ tấn công)", "Hệ thống giám sát (Receiver )"),
    horizontal=True
)

st.markdown("---")

video_constraints = {
    "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
    "audio": False,
}

def _render_history_content():
    st.subheader("Lịch sử cảnh báo theo thời gian thực")

    if st.button("Xóa lịch sử"):
        with state_lock:
            detection_logs.clear()
            last_logged_status = None
            fake_streak_start_time = None
            last_fake_log_time = None

    with state_lock:
        logs_snapshot = list(detection_logs)

    if logs_snapshot:
        st.dataframe(logs_snapshot, use_container_width=True, hide_index=True)
    else:
        st.caption("Chưa ghi nhận cảnh báo nào (FAKE liên tục >= 2s / Ảnh tĩnh / Không thấy mặt).")

if hasattr(st, "fragment"):
    @st.fragment(run_every=1.5)
    def render_detection_history():
        _render_history_content()
else:
    def render_detection_history():
        _render_history_content()
        if st.checkbox("Tự động làm mới lịch sử mỗi 1.5 giây", value=True):
            time.sleep(1.5)
            st.rerun()

if role == "Người phát (Sender / Kẻ tấn công)":
    st.subheader("Luồng phát Video (Sender)")
    st.info("Chọn camera và bấm **START**.")

    webrtc_streamer(
        key=f"sender-strict-{room_id}",
        mode=WebRtcMode.SENDONLY,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints=video_constraints,
        video_html_attrs=VideoHTMLAttributes(autoPlay=True, controls=True, muted=True),
    )
else:
    st.subheader("Luồng xem & Phân tích (Receiver)")
    st.info("Bấm **START** để nhận luồng video. Hệ thống có thêm bộ nhận diện ảnh tĩnh trao màn hình.")

    webrtc_streamer(
        key=f"receiver-strict-{room_id}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        video_frame_callback=process_video_frame,
        media_stream_constraints=video_constraints,
        video_html_attrs=VideoHTMLAttributes(autoPlay=True, controls=True, muted=False),
    )

    st.markdown("---")
    render_detection_history()