import cv2
import numpy as np
import gradio as gr
from tensorflow.keras.models import load_model

# Load the trained model
model_path = 'best_emotion_model.h5'
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
model = load_model(model_path)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

def predict_emotion(image):
    if image is None:
        return None
    
    # Convert RGB to BGR for OpenCV
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Preprocess face
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
        roi_input = roi_gray.astype('float32') / 255.0
        roi_input = np.expand_dims(roi_input, axis=0)
        roi_input = np.expand_dims(roi_input, axis=-1)

        # Predict
        prediction = model.predict(roi_input, verbose=0)
        max_index = np.argmax(prediction[0])
        emotion = emotion_labels[max_index]
        confidence = prediction[0][max_index]

        # Draw on frame
        color = (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{emotion} ({confidence:.1%})", (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Convert back to RGB for Gradio
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# Create Gradio Interface
demo = gr.Interface(
    fn=predict_emotion,
    inputs=gr.Image(label="Webcam/Upload Image"),
    outputs=gr.Image(label="Emotion Recognition Result"),
    title="Real-time Emotion Recognition Demo",
    description="This demo uses a CNN model trained on the FER2013 dataset to recognize 7 different emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise.",
    flagging_mode="never"
)

if __name__ == "__main__":
    print("\n" + "="*50)
    print("DEMO ĐANG CHẠY! Vui lòng mở trình duyệt và truy cập:")
    print("http://127.0.0.1:7860")
    print("="*50 + "\n")
    demo.launch(theme="soft")
