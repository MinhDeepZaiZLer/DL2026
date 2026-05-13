import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# Set environment variable to suppress some TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Load the trained model
model_path = 'best_emotion_model.h5'
print(f"--- Đang tải mô hình từ {model_path}... ---")
try:
    # Compile=False prevents some warnings when loading
    model = load_model(model_path, compile=False)
    print("--- Mô hình đã tải thành công! ---")
except Exception as e:
    print(f"Lỗi tải mô hình: {e}")
    exit()

# Nhãn cảm xúc
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Tải Face Detector
cascade_path = 'haarcascade_frontalface_default.xml'
if not os.path.exists(cascade_path):
    print(f"Lỗi: Không tìm thấy file {cascade_path}")
    exit()
face_cascade = cv2.CascadeClassifier(cascade_path)

# Thử mở camera (thử index 0, 1, 2)
cap = None
for i in [0, 1, 2]:
    print(f"Đang thử mở Camera index {i}...")
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"--- Đã kết nối với Camera {i}! ---")
        break
    cap.release()

if cap is None or not cap.isOpened():
    print("Lỗi: Không thể mở bất kỳ Camera nào. Hãy kiểm tra kết nối webcam.")
    exit()

print("\n>>> ĐANG CHẠY DEMO REAL-TIME...")
print(">>> Cửa sổ camera sẽ hiện lên trong giây lát.")
print(">>> Nhấn phím 'q' để thoát.")

cv2.namedWindow('Nhan dien Cam xuc Real-time', cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Lỗi: Không thể đọc frame từ camera.")
        break

    frame = cv2.flip(frame, 1) # Lật ảnh như gương
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Phát hiện khuôn mặt
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # Vẽ khung
        color = (255, 191, 0) # Cyan-Blue
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Cắt và tiền xử lý
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_input = roi_gray.astype('float32') / 255.0
        roi_input = np.expand_dims(roi_input, axis=0)
        roi_input = np.expand_dims(roi_input, axis=-1)

        # Dự đoán
        prediction = model.predict(roi_input, verbose=0)
        max_index = np.argmax(prediction[0])
        emotion = emotion_labels[max_index]
        prob = prediction[0][max_index]

        # Hiển thị chữ
        text = f"{emotion} ({prob*100:.1f}%)"
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow('Nhan dien Cam xuc Real-time', frame)

    # Đợi 10ms mỗi frame để cửa sổ có thời gian cập nhật
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("--- Đã đóng Demo. ---")
