import cv2
from ultralytics import YOLO
import time

# Load model
model = YOLO("yolov8n.pt")

# RTSP stream
cap = cv2.VideoCapture("rtsp://admin:Nvr@spritle@172.16.16.29:554/streaming/channels/1")

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# AC Logic variables
AC_STATUS = "OFF"
last_seen = time.time()
THRESHOLD = 20

# ROI
x1, y1 = 200, 100
x2, y2 = 650, 500

# Tracking memory
active_ids = set()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (800, 600))

    # 🔥 TRACKING (IMPORTANT CHANGE)
    results = model.track(frame, persist=True, classes=[0], conf=0.5)

    person_inside = 0
    current_ids = set()

    for r in results:
        if r.boxes.id is not None:   # tracking IDs available
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, ids):
                x_min, y_min, x_max, y_max = map(int, box)

                current_ids.add(track_id)

                # ROI overlap check
                if (x_min < x2 and x_max > x1 and
                    y_min < y2 and y_max > y1):

                    person_inside += 1

                    # Draw ID on person
                    cv2.putText(frame, f"ID: {track_id}",
                                (x_min, y_min - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0,255,0), 2)

    # 🔹 AC Logic (based on tracking)
    if person_inside > 0:
        AC_STATUS = "ON"
        last_seen = time.time()
    else:
        if time.time() - last_seen > THRESHOLD:
            AC_STATUS = "OFF"

    # Draw results
    annotated = results[0].plot()

    # Draw ROI
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255,255,0), 2)

    # Display info
    cv2.putText(annotated, f"Inside: {person_inside}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(annotated, f"AC: {AC_STATUS}", (10,70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Smart AC Tracking", annotated)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()