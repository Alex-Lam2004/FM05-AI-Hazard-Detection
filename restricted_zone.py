
import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolo26n.pt")

# Use 0 for webcam, or a video file path
VIDEO_SOURCE = 0
# VIDEO_SOURCE = "test_videos/pets.mp4"

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError("Could not open video source")

while True:
    success, frame = cap.read()

    if not success:
        break

    height, width = frame.shape[:2]

    # Restricted zone
    zone_x1 = int(width * 0.65)
    zone_y1 = int(height * 0.35)
    zone_x2 = int(width * 0.95)
    zone_y2 = int(height * 0.95)

    # Detect people, cats and dogs
    results = model.predict(
        frame,
        classes=[0, 15, 16],
        conf=0.4,
        verbose=False
    )

    warnings = set()

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        class_id = int(box.cls[0])
        object_name = model.names[class_id]

        # Approximate floor-contact point
        foot_x = (x1 + x2) // 2
        foot_y = y2

        inside = (
            zone_x1 <= foot_x <= zone_x2
            and zone_y1 <= foot_y <= zone_y2
        )

        if inside:
            warnings.add(object_name)
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(
            frame, (x1, y1), (x2, y2), color, 2
        )

        cv2.circle(
            frame, (foot_x, foot_y), 5, color, -1
        )

        cv2.putText(
            frame,
            object_name.upper(),
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    # Draw restricted zone
    cv2.rectangle(
        frame,
        (zone_x1, zone_y1),
        (zone_x2, zone_y2),
        (0, 0, 255),
        2
    )

    # Alert status
    if warnings:
        status = (
            "RESTRICTED: "
            + ", ".join(sorted(warnings)).upper()
        )
        status_color = (0, 0, 255)
    else:
        status = "ZONE CLEAR"
        status_color = (0, 255, 0)

    cv2.putText(
        frame,
        status,
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2
    )

    cv2.imshow(
        "Person and Pet Restricted Zone Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
