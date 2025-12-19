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
scan_interval = 0.75  # Quét nhanh hơn (0.5 giây/lần)
last_scan_time = 0
current_results = []

print(f"Đã kích hoạt chế độ quét {scan_interval} giây/lần. Nhấn ESC để thoát.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()

    # --- PHẦN 1: CHẠY AI (CÓ DELAY) ---
    if current_time - last_scan_time >= scan_interval:
        try:
            # Dùng backend 'ssd' sẽ chuẩn hơn opencv, nhưng nếu lỗi thì đổi lại 'opencv'
            # enforce_detection=False để không bị crash nếu không thấy mặt
            results = DeepFace.analyze(frame, actions=['emotion'], 
                                     enforce_detection=False, 
                                     detector_backend='opencv')
            current_results = results
            last_scan_time = current_time
        except Exception as e:
            current_results = []

    # --- PHẦN 2: VẼ LÊN MÀN HÌNH (KHÔNG DELAY) ---
    
    # Vẽ khung chữ nhật
    for face in current_results:
        region = face['region']
        x, y, w, h = region['x'], region['y'], region['w'], region['h']
        cv2.rectangle(frame, (x, y), (x + w, y + h), color_box, 2)
        
        # Vẽ thanh thời gian chờ (Progress Bar) trên đầu
        time_elapsed = current_time - last_scan_time
        if time_elapsed < scan_interval:
            percentage = 1 - (time_elapsed / scan_interval)
            bar_width = int(w * percentage)
            cv2.rectangle(frame, (x, y - 10), (x + w, y - 5), (100, 100, 100), -1)
            cv2.rectangle(frame, (x, y - 10), (x + bar_width, y - 5), (0, 255, 255), -1)

    # Viết chữ (Xử lý logic ưu tiên cảm xúc)
    if len(current_results) > 0:
        cv2_im_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(cv2_im_rgb)
        draw = ImageDraw.Draw(pil_im)

        for face in current_results:
            region = face['region']
            x, y = region['x'], region['y']

            # --- LOGIC MỚI: DÌM HÀNG TRUNG LẬP ---
            try:
                # Lấy danh sách tất cả cảm xúc
                all_emotions = face['emotion']
                
                # Tạo bản sao và xóa neutral đi để tìm cảm xúc phụ mạnh nhất
                emotions_no_neutral = all_emotions.copy()
                if 'neutral' in emotions_no_neutral:
                    del emotions_no_neutral['neutral']
                
                # Tìm cảm xúc mạnh nhất trong nhóm còn lại
                dominant_sub_emotion = max(emotions_no_neutral, key=emotions_no_neutral.get)
                sub_score = emotions_no_neutral[dominant_sub_emotion]

                # Nếu cảm xúc phụ này > 20%, lấy nó luôn. Nếu không thì mới chấp nhận Trung lập
                if sub_score > 30.0:
                    final_emotion = dominant_sub_emotion
                    display_score = sub_score
                else:
                    final_emotion = 'neutral'
                    display_score = all_emotions['neutral']

                vietnamese_label = emotion_dict.get(final_emotion, final_emotion)
                text_display = f"{vietnamese_label} ({int(display_score)}%)"
                
                draw.text((x, y - 40), text_display, font=font, fill=(0, 255, 0))
            
            except Exception:
                pass # Bỏ qua nếu lỗi tính toán nhỏ

        frame = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)

    cv2.imshow('AI Nhận Diện Cảm Xúc (Nhấn ESC để thoát)', frame)

    if cv2.waitKey(1) == 27: # ESC
        break

cap.release()
cv2.destroyAllWindows()