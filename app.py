import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import time

# CONFIGURABLE VALUES
PEOPLE_TO_TRACK = 5  # How many people's speed to store for threshold calculation
SPEED_WINDOW_SEC = 5.0  # Only keep speed for last 5 seconds
VIOLATION_FRAME_WINDOW = 10  # Number of frames to look back for violation counting
VIOLATION_MIN_COUNT = 4      # Minimum number of violation frames in window to mark as violation

# Detection and Tracking Setup
model = YOLO("yolov8s.pt")  # Or "yolov8s.pt" for bigger model
video_path = "/Users/ashu/Downloads/cada8a65-16db-45ec-8010-b0d76e0596ac_0038-15767334000.ts.mp4"
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

# For each person, store a deque of (center_point, timestamp)
person_tracks = defaultdict(lambda: deque())
# For calibration: store all speeds for first 5 seconds, for first 5 unique persons
calibration_speeds = defaultdict(list)  # person_id -> list of speeds
calibration_start_time = None
calibration_done = False
threshold = None  # Will be set after calibration

# For each person, store a deque of booleans (True if speed > threshold in that frame)
person_violation_history = defaultdict(lambda: deque(maxlen=VIOLATION_FRAME_WINDOW))

def get_center_point(bbox):
    """Get center coordinates from bbox = [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    return (center_x, center_y)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_time = time.time()  # Get the current time in seconds

    # Start calibration timer on first frame
    if calibration_start_time is None:
        calibration_start_time = frame_time

    # Use Ultralytics YOLO's built-in ByteTrack tracker for tracking
    # The 'track' method returns a Results object with .boxes and .boxes.id for tracked IDs
    results = model.track(frame, persist=True, classes=[0], tracker="bytetrack.yaml")[0]  # Class 0 is person

    det_boxes = results.boxes.xyxy.cpu().numpy()
    # Use tracker IDs from ByteTrack
    det_ids = (
        results.boxes.id.int().cpu().numpy().tolist()
        if getattr(results.boxes, 'id', None) is not None
        else [None] * len(det_boxes)
    )

    for i, bbox in enumerate(det_boxes):
        person_id = int(det_ids[i]) if det_ids[i] is not None else i
        bc = get_center_point(bbox)
        curr_time = time.time()  # Use wall-clock time for speed calculation
        # Add current point to track
        person_tracks[person_id].append((bc, curr_time))
        # Only keep enough points to cover the last SPEED_WINDOW_SEC seconds
        while len(person_tracks[person_id]) >= 2:
            first_time = person_tracks[person_id][0][1]
            last_time = person_tracks[person_id][-1][1]
            if (last_time - first_time) > SPEED_WINDOW_SEC:
                person_tracks[person_id].popleft()
            else:
                break

        # Calculate speed over the last SPEED_WINDOW_SEC window
        avg_speed = 0.0
        if len(person_tracks[person_id]) >= 2:
            # Calculate distances and times for each step in the window
            total_dist = 0.0
            total_time = 0.0
            pts = list(person_tracks[person_id])
            for (pt1, t1), (pt2, t2) in zip(pts, pts[1:]):
                dist = np.linalg.norm(np.array(pt2) - np.array(pt1))
                time_elapsed = t2 - t1
                if time_elapsed > 0:
                    total_dist += dist
                    total_time += time_elapsed
            avg_speed = total_dist / total_time if total_time > 0 else 0.0

            # During calibration (first 5 seconds), collect speeds for first 5 unique persons
            if not calibration_done:
                elapsed = curr_time - calibration_start_time
                if elapsed <= 5.0:
                    if len(calibration_speeds) < PEOPLE_TO_TRACK or person_id in calibration_speeds:
                        # Only calibrate with speeds > 100 px/sec
                        if avg_speed > 10.0:
                            calibration_speeds[person_id].append(avg_speed)
                else:
                    # After 5 seconds, compute threshold if not already done
                    if not calibration_done:
                        # Take all speeds from first 5 unique persons
                        all_speeds = []
                        for pid, speeds in list(calibration_speeds.items())[:PEOPLE_TO_TRACK]:
                            all_speeds.extend(speeds)
                        if all_speeds:
                            mean_speed = np.mean(all_speeds)
                            threshold = mean_speed * 1.8  # Slightly more than mean
                        else:
                            threshold = 0.0
                        calibration_done = True

            # Violation logic: maintain a history of violation status for each person
            violation_this_frame = False
            if threshold is not None and avg_speed > threshold and calibration_done:
                violation_this_frame = True
            # Update violation history for this person
            person_violation_history[person_id].append(violation_this_frame)
            # Count number of violations in last N frames
            violation_count = sum(person_violation_history[person_id])

            # Overlay based on violation count in last N frames
            box_color = (0, 255, 0)  # Green (normal)
            label = "Normal"
            if violation_count >= VIOLATION_MIN_COUNT:
                box_color = (0, 0, 255)  # Red (violation)
                label = "Violation"

            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Prepare text for overlay: show avg speed in px/sec
            speed_text = f"Speed: {avg_speed:.1f} px/s"
            cv2.putText(frame, speed_text, (x1, y1-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            cv2.putText(frame, label, (x1, y2+25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2)

    # Print threshold in top left corner (only after calibration)
    if calibration_done and threshold is not None:
        threshold_text = f"Threshold: {threshold:.1f} px/s"
    elif not calibration_done:
        threshold_text = "Calibrating threshold..."
    else:
        threshold_text = "Threshold: --"
    cv2.putText(frame, threshold_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

    cv2.imshow("Person Speed Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
