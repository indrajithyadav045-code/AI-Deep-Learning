"""Vehicle detection and counting with YOLOv8 + ByteTrack."""
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="input video file")
    parser.add_argument("--model", default="yolov8m.pt", help="YOLOv8 model weights")
    parser.add_argument("--line", type=float, default=0.5, help="counting line position (0 to 1)")
    parser.add_argument("--conf", type=float, default=0.3, help="minimum detection confidence")
    parser.add_argument("--imgsz", type=int, default=640, help="detector input size")
    parser.add_argument("--out", default="output", help="output folder")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.line <= 1:
        raise SystemExit("--line must be between 0 and 1")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    line_y = int(height * args.line)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output / "counted.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise SystemExit("Cannot create output video; check the video codec and output path")

    model = YOLO(args.model)
    last_y = {}
    counted = set()
    events = []
    frame_no = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", conf=args.conf,
                imgsz=args.imgsz, classes=list(VEHICLES), agnostic_nms=True, verbose=False
            )[0]

            if result.boxes.id is not None:
                for box, track_id, class_id in zip(
                    result.boxes.xyxy.tolist(), result.boxes.id.int().tolist(), result.boxes.cls.int().tolist()
                ):
                    x1, y1, x2, y2 = map(int, box)
                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                    previous_y = last_y.get(track_id)
                    if previous_y is not None and track_id not in counted and (previous_y < line_y) != (center_y < line_y):
                        counted.add(track_id)
                        direction = "down" if center_y > previous_y else "up"
                        events.append((frame_no, round(frame_no / fps, 2), track_id, VEHICLES[class_id], direction))
                    last_y[track_id] = center_y

                    color = (0, 200, 0) if track_id in counted else (0, 165, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{VEHICLES[class_id]} #{track_id}", (x1, max(y1 - 6, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.circle(frame, (center_x, center_y), 4, color, -1)

            cv2.line(frame, (0, line_y), (width, line_y), (0, 0, 255), 2)
            upward = sum(event[4] == "up" for event in events)
            cv2.putText(frame, f"Total: {len(events)}  Up: {upward}  Down: {len(events) - upward}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(frame)
            frame_no += 1
    finally:
        cap.release()
        writer.release()

    with (output / "counts.csv").open("w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "time_s", "track_id", "class", "direction"])
        csv_writer.writerows(events)

    print(f"Processed {frame_no} frames. Vehicles counted: {len(events)}")
    for vehicle_name in VEHICLES.values():
        count = sum(event[3] == vehicle_name for event in events)
        if count:
            print(f"  {vehicle_name}: {count}")


if __name__ == "__main__":
    main()
