# AI / ML Engineer Practical Assessment

## Exercise 1: Mall video object counting

Reads a video, detects objects with a pretrained YOLO model, tracks them across frames, and outputs JSON with each unique object, the count per type and the total.

### Run

```bash
pip install -r requirements.txt
python practical.py path/to/video.mp4          # writes output/output.json and output/annotated.mp4
python practical.py path/to/video.mp4 --show   # also shows the live tracking window (press q to stop)
```

The YOLO weights (`yolo11n.pt`) download automatically the first time the script runs.

### Model

- **Detection:** Ultralytics YOLO11n, pretrained on COCO (no training).
- **Classes counted:** person, backpack, handbag, suitcase and bottle. Bottle is included because the sample clip mainly shows bottles on shelves.
- **Confidence threshold:** 0.4.

### Avoiding double counting

- Tracking uses ByteTrack (`model.track(..., persist=True, tracker="bytetrack.yaml")`), which gives each object a track ID that stays the same from frame to frame.
- An object is recorded only the first time its track ID appears, along with the second it was first seen.
- The counts come from unique track IDs, not from detections in each frame.

### Sample output

See [`output/output.json`](output/output.json) and [`output/annotated.mp4`](output/annotated.mp4). On the sample clip (447 frames at about 30 fps) the script found 38 unique objects, all bottles.

### Limitations and improvements

- If a bottle is hidden or leaves the frame and comes back, ByteTrack can give it a new ID. This inflates the count, so 38 is probably higher than the real number.
- YOLO11n is the smallest model. A larger model (`yolo11s`/`m`) or a tracker with re-identification (BoT-SORT with ReID) would cut down on ID switches.
- COCO labels are generic ("bottle"). CLIP or OCR on the labels could give specific product names.
- Every frame is processed. Skipping frames would make it faster.

## Tools used

- Ultralytics YOLO11, ByteTrack, OpenCV
- AI coding assistant: Claude Code (debugging and README)
