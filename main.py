import cv2
import math
import os
import time

from collections import deque
from ultralytics import YOLO


# ============================================================
# SETTINGS
# ============================================================

MODEL_NAME = "yolo26n-pose.pt"

# YOLO detection confidence
CONFIDENCE = 0.35

# Body orientation
# 0 degrees  = upright
# 90 degrees = horizontal
HORIZONTAL_ANGLE = 45
UPRIGHT_ANGLE = 30

# Bounding box width / height
HORIZONTAL_ASPECT_RATIO = 0.75

# ------------------------------------------------------------
# FALL MOVEMENT SETTINGS testing git hello
# ------------------------------------------------------------

# A fall must happen within roughly this amount of time.
# Smaller = harder for slow lying-down movements to trigger.
FALL_MOTION_WINDOW = 0.65

# Person's body center must drop at least this much
# relative to the height of the camera image.
MIN_VERTICAL_DROP = 0.12

# Required downward movement speed.
DOWNWARD_SPEED_THRESHOLD = 0.22

# Person must have been upright this recently.
UPRIGHT_LOOKBACK_SECONDS = 0.9

# Must remain horizontal before confirming the fall.
FALL_CONFIRM_SECONDS = 1.0

# Must remain upright this long to clear a detected fall.
RECOVERY_SECONDS = 2.0

# Amount of movement history to keep.
HISTORY_SECONDS = 2.0

# Folder for fall screenshots.
EVENT_FOLDER = "fall_events"


# ============================================================
# SETUP
# ============================================================

os.makedirs(EVENT_FOLDER, exist_ok=True)

model = YOLO(MODEL_NAME)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam.")
    exit()


# Information stored separately for each tracked person
person_data = {}


def create_person_state():
    return {
        "history": deque(),
        "state": "NORMAL",
        "candidate_start": None,
        "recovery_start": None,
        "snapshot_saved": False
    }


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_center(point1, point2):
    """
    Find midpoint between two body keypoints.
    """

    x = (point1[0] + point2[0]) / 2
    y = (point1[1] + point2[1]) / 2

    return x, y


def calculate_body_angle(shoulder_center, hip_center):
    """
    Calculates body angle relative to vertical.

    Standing:
        approximately 0 degrees

    Horizontal:
        approximately 90 degrees
    """

    dx = hip_center[0] - shoulder_center[0]
    dy = hip_center[1] - shoulder_center[1]

    angle = math.degrees(
        math.atan2(abs(dx), abs(dy))
    )

    return angle


def clean_old_history(history, current_time):
    """
    Remove samples older than HISTORY_SECONDS.
    """

    while history:

        age = current_time - history[0]["time"]

        if age > HISTORY_SECONDS:
            history.popleft()

        else:
            break


def get_downward_speed(history):
    """
    Calculate approximate downward speed.

    Mainly used for debugging/display.
    """

    if len(history) < 2:
        return 0.0

    newest = history[-1]

    best_speed = 0.0

    for old in history:

        delta_time = newest["time"] - old["time"]

        if 0 < delta_time <= FALL_MOTION_WINDOW:

            vertical_drop = (
                newest["center_y"]
                - old["center_y"]
            )

            speed = vertical_drop / delta_time

            if speed > best_speed:
                best_speed = speed

    return best_speed


def had_recent_downward_motion(history):
    """
    Detect a sudden downward movement.

    A fall requires BOTH:

    1. Enough vertical distance was travelled.
    2. The movement happened quickly enough.

    This helps distinguish a fall from slowly lying down.
    """

    if len(history) < 2:
        return False

    newest = history[-1]

    for old in history:

        delta_time = (
            newest["time"]
            - old["time"]
        )

        # Only examine recent rapid movement.
        if 0 < delta_time <= FALL_MOTION_WINDOW:

            vertical_drop = (
                newest["center_y"]
                - old["center_y"]
            )

            downward_speed = (
                vertical_drop / delta_time
            )

            if (
                vertical_drop >= MIN_VERTICAL_DROP
                and
                downward_speed >= DOWNWARD_SPEED_THRESHOLD
            ):

                return True

    return False


def was_recently_upright(history, current_time):
    """
    Check whether the person was upright shortly
    before becoming horizontal.
    """

    for sample in reversed(history):

        age = current_time - sample["time"]

        if age > UPRIGHT_LOOKBACK_SECONDS:
            break

        if (
            sample["angle"] < UPRIGHT_ANGLE
            and
            sample["aspect_ratio"] < HORIZONTAL_ASPECT_RATIO
        ):

            return True

    return False


def save_fall_snapshot(frame, person_id):
    """
    Save a screenshot whenever a fall is confirmed.
    """

    timestamp = time.strftime(
        "%Y%m%d-%H%M%S"
    )

    filename = os.path.join(
        EVENT_FOLDER,
        f"fall_person_{person_id}_{timestamp}.jpg"
    )

    cv2.imwrite(filename, frame)

    print(
        f"Fall snapshot saved: {filename}"
    )


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame_height, frame_width, _ = frame.shape

    current_time = time.time()


    # ========================================================
    # YOLO POSE + TRACKING
    # ========================================================

    results = model.track(
        frame,
        conf=CONFIDENCE,
        persist=True,
        verbose=False
    )

    result = results[0]

    # Draw YOLO bounding boxes + pose skeleton
    annotated_frame = result.plot()


    # ========================================================
    # PROCESS PEOPLE
    # ========================================================

    if (
        result.boxes is not None
        and result.keypoints is not None
        and result.boxes.id is not None
    ):

        boxes = (
            result.boxes.xyxy
            .cpu()
            .numpy()
        )

        track_ids = (
            result.boxes.id
            .int()
            .cpu()
            .tolist()
        )

        keypoints = (
            result.keypoints.xy
            .cpu()
            .numpy()
        )


        for i, person_id in enumerate(track_ids):

            # Create memory for new person
            if person_id not in person_data:

                person_data[person_id] = (
                    create_person_state()
                )

            state = person_data[person_id]


            # =================================================
            # BOUNDING BOX
            # =================================================

            x1, y1, x2, y2 = boxes[i]

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            box_width = x2 - x1
            box_height = y2 - y1

            if box_height <= 0:
                continue

            aspect_ratio = (
                box_width / box_height
            )


            # =================================================
            # POSE KEYPOINTS
            # =================================================
            #
            # COCO:
            #
            # 5  = left shoulder
            # 6  = right shoulder
            # 11 = left hip
            # 12 = right hip
            #

            person_keypoints = keypoints[i]

            left_shoulder = (
                person_keypoints[5]
            )

            right_shoulder = (
                person_keypoints[6]
            )

            left_hip = (
                person_keypoints[11]
            )

            right_hip = (
                person_keypoints[12]
            )


            important_points = [
                left_shoulder,
                right_shoulder,
                left_hip,
                right_hip
            ]


            # Make sure important pose points were detected
            valid_points = True

            for point in important_points:

                if (
                    point[0] <= 0
                    or
                    point[1] <= 0
                ):

                    valid_points = False


            if not valid_points:
                continue


            # =================================================
            # BODY POSITION
            # =================================================

            shoulder_center = get_center(
                left_shoulder,
                right_shoulder
            )

            hip_center = get_center(
                left_hip,
                right_hip
            )


            body_angle = calculate_body_angle(
                shoulder_center,
                hip_center
            )


            body_center_y = (
                shoulder_center[1]
                +
                hip_center[1]
            ) / 2


            # Normalize vertical position:
            #
            # top    = 0
            # bottom = 1
            #
            normalized_center_y = (
                body_center_y
                /
                frame_height
            )


            # =================================================
            # STORE MOVEMENT HISTORY
            # =================================================

            state["history"].append({
                "time": current_time,
                "center_y": normalized_center_y,
                "angle": body_angle,
                "aspect_ratio": aspect_ratio
            })


            clean_old_history(
                state["history"],
                current_time
            )


            # =================================================
            # ANALYZE MOVEMENT
            # =================================================

            downward_speed = (
                get_downward_speed(
                    state["history"]
                )
            )


            rapid_downward_motion = (
                had_recent_downward_motion(
                    state["history"]
                )
            )


            recently_upright = (
                was_recently_upright(
                    state["history"],
                    current_time
                )
            )


            # =================================================
            # POSTURE
            # =================================================

            is_horizontal = (
                body_angle > HORIZONTAL_ANGLE
                or
                aspect_ratio > HORIZONTAL_ASPECT_RATIO
            )


            is_upright = (
                body_angle < UPRIGHT_ANGLE
                and
                aspect_ratio < HORIZONTAL_ASPECT_RATIO
            )


            # =================================================
            # FALL STATE MACHINE
            # ========================================================
            #
            # NORMAL
            #
            #    ↓ rapid movement + horizontal
            #
            # POSSIBLE FALL
            #
            #    ↓ remains down
            #
            # FALL DETECTED
            #
            # ========================================================


            # -------------------------------------------------
            # NORMAL
            # -------------------------------------------------

            if state["state"] == "NORMAL":

                if (
                    recently_upright
                    and
                    rapid_downward_motion
                    and
                    is_horizontal
                ):

                    state["state"] = "CANDIDATE"

                    state["candidate_start"] = (
                        current_time
                    )

                    print(
                        f"Possible fall: Person {person_id}"
                    )


            # -------------------------------------------------
            # POSSIBLE FALL
            # -------------------------------------------------

            elif state["state"] == "CANDIDATE":

                if is_horizontal:

                    candidate_duration = (
                        current_time
                        -
                        state["candidate_start"]
                    )

                    if (
                        candidate_duration
                        >=
                        FALL_CONFIRM_SECONDS
                    ):

                        state["state"] = "FALL"

                        state["snapshot_saved"] = False

                        print(
                            f"FALL DETECTED - Person {person_id}"
                        )


                else:

                    # Person became upright again before
                    # the fall was confirmed.
                    state["state"] = "NORMAL"

                    state["candidate_start"] = None


            # -------------------------------------------------
            # FALL DETECTED
            # -------------------------------------------------

            elif state["state"] == "FALL":

                # Save screenshot once
                if not state["snapshot_saved"]:

                    save_fall_snapshot(
                        annotated_frame,
                        person_id
                    )

                    state["snapshot_saved"] = True


                # ------------------------------------------------
                # RECOVERY
                # ------------------------------------------------

                if is_upright:

                    if state["recovery_start"] is None:

                        state["recovery_start"] = (
                            current_time
                        )


                    elif (
                        current_time
                        -
                        state["recovery_start"]
                        >=
                        RECOVERY_SECONDS
                    ):

                        state["state"] = "NORMAL"

                        state["candidate_start"] = None

                        state["recovery_start"] = None

                        state["snapshot_saved"] = False

                        print(
                            f"Person {person_id} recovered."
                        )


                else:

                    state["recovery_start"] = None


            # =================================================
            # DISPLAY STATE
            # =================================================

            if state["state"] == "NORMAL":

                status_text = "NORMAL"

                color = (0, 255, 0)


            elif state["state"] == "CANDIDATE":

                status_text = "POSSIBLE FALL"

                color = (0, 255, 255)


            else:

                status_text = "FALL DETECTED"

                color = (0, 0, 255)


            # =================================================
            # PERSON STATUS
            # =================================================

            cv2.putText(
                annotated_frame,

                f"Person {person_id}: {status_text}",

                (
                    x1,
                    max(y1 - 40, 25)
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                color,

                2
            )


            cv2.putText(
                annotated_frame,

                f"Angle: {body_angle:.1f}",

                (
                    x1,
                    max(y1 - 15, 50)
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                color,

                2
            )


            # =================================================
            # DEBUG INFORMATION
            # =================================================

            debug_text = (
                f"ID:{person_id}  "
                f"Angle:{body_angle:.0f}  "
                f"Ratio:{aspect_ratio:.2f}  "
                f"Speed:{downward_speed:.2f}  "
                f"Upright:{recently_upright}  "
                f"RapidDrop:{rapid_downward_motion}  "
                f"State:{state['state']}"
            )


            cv2.putText(
                annotated_frame,

                debug_text,

                (
                    15,
                    frame_height - 25
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.48,

                (255, 255, 255),

                2
            )


    # ========================================================
    # GLOBAL FALL WARNING
    # ========================================================

    fall_exists = any(
        person["state"] == "FALL"
        for person in person_data.values()
    )


    if fall_exists:

        cv2.rectangle(
            annotated_frame,

            (0, 0),

            (frame_width, 70),

            (0, 0, 255),

            -1
        )


        cv2.putText(
            annotated_frame,

            "WARNING: FALL DETECTED",

            (20, 48),

            cv2.FONT_HERSHEY_SIMPLEX,

            1.2,

            (255, 255, 255),

            3
        )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "AI Fall Hazard Detection",
        annotated_frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()