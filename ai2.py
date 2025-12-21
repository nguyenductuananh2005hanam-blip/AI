import cv2
import numpy as np
import time
from deepface import DeepFace
from PIL import ImageFont, ImageDraw, Image

# 1. Từ điển dịch cảm xúc
emotion_dict = {
    "angry": "Giận dữ",
    "disgust": "Ghê sợ",
    "fear": "Sợ hãi",
    "happy": "Hạnh phúc",
    "sad": "Buồn",
    "surprise": "Bất ngờ",
    "neutral": "Trung lập"
}

# 2. Cài đặt Font chữ
try:
    font = ImageFont.truetype("arial.ttf", 32)
except IOError:
    print("Cảnh báo: Không tìm thấy font arial.ttf. Đang dùng font mặc định.")
    font = ImageFont.load_default()

color_box = (0, 255, 0)

cap = cv2.VideoCapture(0)

# --- CẤU HÌNH ---
scan_interval = 0.75  # 0.5 giây quét 1 lần
last_scan_time = 0
current_results = []

print(f"Đã kích hoạt chế độ chuẩn (Không can thiệp). Nhấn ESC để thoát.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()

    # --- PHẦN 1: CHẠY AI ---
    if current_time - last_scan_time >= scan_interval:
        try:
            results = DeepFace.analyze(frame, actions=['emotion'], 
                                     enforce_detection=False, 
                                     detector_backend='opencv')
            current_results = results
            last_scan_time = current_time
        except Exception:
            current_results = []

    # --- PHẦN 2: HIỂN THỊ ---
    
    # Vẽ khung
    for face in current_results:
        region = face['region']
        x, y, w, h = region['x'], region['y'], region['w'], region['h']
        cv2.rectangle(frame, (x, y), (x + w, y + h), color_box, 2)
        
        # Thanh đếm ngược (Progress Bar)
        time_elapsed = current_time - last_scan_time
        if time_elapsed < scan_interval:
            percentage = 1 - (time_elapsed / scan_interval)
            bar_width = int(w * percentage)
            cv2.rectangle(frame, (x, y - 10), (x + w, y - 5), (100, 100, 100), -1)
            cv2.rectangle(frame, (x, y - 10), (x + bar_width, y - 5), (0, 255, 255), -1)

    # Viết chữ (Logic gốc - Đơn giản)
    if len(current_results) > 0:
        cv2_im_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(cv2_im_rgb)
        draw = ImageDraw.Draw(pil_im)

        for face in current_results:
            region = face['region']
            x, y = region['x'], region['y']

            # --- SỬA LẠI: LẤY TRỰC TIẾP CẢM XÚC MẠNH NHẤT ---
            # Đây là cách lấy dữ liệu chuẩn của DeepFace
            english_emotion = face['dominant_emotion']
            
            # Lấy điểm số % của cảm xúc đó
            score = face['emotion'][english_emotion]
            
            # Dịch sang tiếng Việt
            vietnamese_label = emotion_dict.get(english_emotion, english_emotion)
            
            # Hiển thị
            text_display = f"{vietnamese_label} ({int(score)}%)"
            draw.text((x, y - 40), text_display, font=font, fill=(0, 255, 0))

        frame = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)

    cv2.imshow('AI Nhận Diện Cảm Xúc (Logic Gốc)', frame)

    if cv2.waitKey(1) == 27: # ESC
        break

cap.release()
cv2.destroyAllWindows()