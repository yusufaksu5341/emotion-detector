import cv2
from deepface import DeepFace
import time

cap = cv2.VideoCapture(0)

last_update_time = 0
update_interval = 1  # saniye
last_emotion = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()

    # Her 2 saniyede bir duygu analizi yap
    if current_time - last_update_time > update_interval:
        try:
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            last_emotion = result[0]['dominant_emotion']
            x, y, w, h = result[0]['region']['x'], result[0]['region']['y'], result[0]['region']['w'], result[0]['region']['h']
            last_update_time = current_time
        except Exception:
            x, y, w, h = 50, 50, 100, 100  # varsayılan koordinatlar

    # Duygu bilgisini göster
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(frame, last_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
