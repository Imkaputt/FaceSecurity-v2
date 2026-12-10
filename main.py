import cv2
import csv
import os
import time
import threading
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from deepface import DeepFace
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

DATABASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "events.csv")

MODEL_NAME = "ArcFace"
THRESHOLD = 0.75

# --- НАСТРОЙКА MEDIAPIPE (НОВЫЙ API) ---
# Скачиваем модель для лица (если ее нет, MediaPipe скачает сам)
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "name", "eyes", "gaze", "emotion"])

def log_event(name, eyes, gaze, emotion):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name, eyes, gaze, emotion])

recognized_data = {}
is_processing = False

def recognize_face_async(face_img, box_coords):
    global is_processing
    try:
        # Ищем имя
        results = DeepFace.find(
            img_path=face_img, db_path=DATABASE_PATH, model_name=MODEL_NAME,
            detector_backend="opencv", enforce_detection=False, silent=True
        )
        name = "Unknown"
        if results and len(results[0]) > 0:
            best = results[0].iloc[0]
            if best["distance"] <= THRESHOLD:
                name = os.path.basename(os.path.dirname(best["identity"]))

        # Ищем эмоции
        emotion = "neutral"
        try:
            emotion_analysis = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False, silent=True)
            if emotion_analysis:
                emotion = emotion_analysis[0]['dominant_emotion']
        except:
            pass

        recognized_data[box_coords] = {"name": name, "emotion": emotion}
        log_event(name, "Open", "Forward", emotion)
        
    except Exception as e:
        print(f"Ошибка DeepFace: {e}")
    finally:
        is_processing = False

def main():
    global is_processing
    yolo = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print("Камера не найдена")
        return

    print("Система запущена. Нажми 'q' для выхода.")
    last_process_time = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        results = yolo(frame, classes=[0], conf=0.4, verbose=False)[0]
        
        # Конвертируем кадр для MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Анализируем лицо через MediaPipe
        detection_result = detector.detect(mp_image)

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0: continue
            
            box_coords = (x1, y1, x2, y2)
            
            now = time.time()
            if now - last_process_time > 3 and not is_processing:
                is_processing = True
                threading.Thread(target=recognize_face_async, args=(person_crop.copy(), box_coords), daemon=True).start()
                last_process_time = now

            data = recognized_data.get(box_coords, {"name": "Scanning...", "emotion": "..."})

            eyes_status = "Open"
            gaze_status = "Forward"
            
            # Если MediaPipe нашел лицо в кадре
            if detection_result.face_landmarks:
                for face_landmarks in detection_result.face_landmarks:
                    # В новом API точки — это просто список координат
                    # Индексы левого и правого глаза (верхнее и нижнее веко)
                    left_eye_top = face_landmarks[159]
                    left_eye_bottom = face_landmarks[145]
                    right_eye_top = face_landmarks[386]
                    right_eye_bottom = face_landmarks[374]
                    
                    # Расстояние между веками
                    left_eye_dist = abs(left_eye_top.y - left_eye_bottom.y)
                    right_eye_dist = abs(right_eye_top.y - right_eye_bottom.y)
                    
                    # Если расстояние слишком маленькое — глаза закрыты
                    if left_eye_dist < 0.01 and right_eye_dist < 0.01:
                        eyes_status = "Closed (Blinking)"
                    
                    # Взгляд (по зрачку относительно носа)
                    # 1 — нос, 468 — левый зрачок, 473 — правый зрачок
                    nose_x = face_landmarks[1].x
                    left_iris_x = face_landmarks[468].x
                    
                    if abs(left_iris_x - nose_x) > 0.03:
                        gaze_status = "Averted (Looking away)"

            # Рисуем
            color = (0, 255, 0) if data["name"] not in ["Unknown", "Scanning..."] else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            cv2.putText(frame, f"Name: {data['name']}", (x1, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Eyes: {eyes_status} | Gaze: {gaze_status}", (x1, y1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"Emotion: {data['emotion']}", (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if len(recognized_data) > 10:
            recognized_data.clear()

        cv2.imshow("FaceSecurity AI", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()