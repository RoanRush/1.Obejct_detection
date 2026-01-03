import cv2
from ultralytics import YOLO
model = YOLO("yolo11m.pt")  # load a pretrained model (recommended for training)

cap = cv2.VideoCapture(0)
print("Ai is starting... press 'q' to quit")

while cap.isOpened():
    success, frame = cap.read()
    if success:
        results = model(frame, device=0, conf = 0.50, imgsz=640)
        annotated_frame = results[0].plot()
        cv2.imshow("RTX 5060 real time AI detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()