import cv2
import numpy as np
import os
import sys
from collections import deque
from tensorflow.keras.models import load_model

# 1. Cấu hình
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
model_path = 'best_emotion_model.h5'

# 2. Khởi tạo mô hình và bộ dò khuôn mặt (Dùng đường dẫn an toàn của OpenCV)
try:
    model = load_model(model_path, compile=False)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    print("--- Ứng dụng đã khởi động thành công. Nhấn 'q' để thoát. ---")
except Exception as e:
    print(f"Lỗi khởi tạo: {e}")
    sys.exit()

# 3. Biến quản lý trạng thái
history = deque(maxlen=50) # Lưu 50 frame để tính điểm trung bình mượt mà
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Lỗi: Không thể mở webcam.")
    sys.exit()

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Lật ảnh gương
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        # Tiền xử lý khuôn mặt
        roi = cv2.resize(gray[y:y+h, x:x+w], (48, 48))
        roi = np.expand_dims(np.expand_dims(roi.astype('float32') / 255.0, 0), -1)
        
        # Dự đoán
        pred = model.predict(roi, verbose=0)
        # Giả định thứ tự nhãn: 0:Angry, 1:Disgust, 2:Fear, 3:Happy, 4:Neutral, 5:Sad, 6:Surprise
        # Tập trung: Happy(3), Neutral(4), Surprise(6)
        is_focused = 1 if np.argmax(pred) in [3, 4, 6] else 0
        history.append(is_focused)

    # Tính điểm 0-100
    score = (sum(history) / len(history)) * 100 if history else 0

    # 4. Vẽ giao diện (Chỉ hiển thị điểm, không hiển thị tên cảm xúc)
    cv2.rectangle(frame, (20, 20), (320, 70), (0, 0, 0), -1) 
    cv2.putText(frame, f"DIEM TAP TRUNG: {int(score)}", (30, 55), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    bar_color = (0, 255, 0) if score > 50 else (0, 0, 255)
    cv2.rectangle(frame, (20, 80), (20 + int(score * 3), 95), bar_color, -1)

    cv2.imshow('Attention Monitor', frame)
    
    # 5. Thoát an toàn
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Giải phóng tài nguyên và thoát hoàn toàn
cap.release()
cv2.destroyAllWindows()
sys.exit()