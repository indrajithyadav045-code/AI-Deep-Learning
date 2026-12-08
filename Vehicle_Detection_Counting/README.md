# Vehicle Detection and Counting Using Deep Learning

Detect cars, motorcycles, buses, and trucks in a video, track them across frames, and count each tracked vehicle once when its bounding-box centre crosses a configurable horizontal line.

## How it works

- **YOLOv8** detects vehicles using a CNN-based object detector. The project uses pretrained COCO weights; it does not train a separate CNN.
- **ByteTrack** associates detections across frames and maintains track IDs.
- **Line-crossing logic** counts a tracked vehicle once when its centre moves across the virtual counting line. Direction is recorded as up or down.

## Requirements

- Python 3.9+
- A video file readable by OpenCV
- Internet access on the first run to download the selected YOLO weights

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python vehicle_counter.py traffic.mp4
```

By default, the script uses `yolov8m.pt`. You can select a different model and configure the detection/counting settings:

```bash
python vehicle_counter.py traffic.mp4 --model yolov8n.pt --line 0.85 --conf 0.3 --imgsz 640 --out output
```

| Argument | Default | Description |
|---|---:|---|
| `video` | required | Input video path |
| `--model` | `yolov8m.pt` | YOLOv8 weights, e.g. `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt` |
| `--line` | `0.5` | Horizontal line position as a fraction of frame height (0 = top, 1 = bottom) |
| `--conf` | `0.3` | Minimum detection confidence |
| `--imgsz` | `640` | YOLO inference image size |
| `--out` | `output` | Output directory |

## Outputs

- `output/counted.mp4`: video annotated with bounding boxes, track IDs, the counting line, and live totals.
- `output/counts.csv`: one row per counted vehicle, including frame, timestamp, track ID, vehicle class, and direction.

## Notes and limitations

- Only cars, motorcycles, buses, and trucks (the corresponding COCO classes) are considered.
- A vehicle is counted when its tracked centre crosses the horizontal line; vehicles that do not cross it are not counted.
- If tracking loses an object and assigns a new ID near the line, a count can be missed or duplicated.
- Detection quality depends on camera angle, lighting, resolution, occlusion, and model choice. Overhead views can be especially challenging for COCO-pretrained weights.
- The sample results in the original project description were manually checked on selected sample clips and are not a general accuracy benchmark.

## Sample videos

You can use sample traffic clips from the [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos).
