"""Mall video object counting: detect + track objects with YOLO11 and ByteTrack.

Usage:
    python practical.py <video.mp4> [--show]
"""
import argparse
import json
import os
from collections import Counter

import cv2
from ultralytics import YOLO

# COCO class ids: person, backpack, handbag, suitcase, bottle
CLASSES = [0, 24, 26, 28, 39]


def count_objects(video_path, show=False, out_dir="output"):
    model = YOLO("yolo11n.pt")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(out_dir, exist_ok=True)
    annotated_path = os.path.join(out_dir, "annotated.mp4")
    writer = cv2.VideoWriter(annotated_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    unique_objects = {}
    frame_number = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        # persist=True keeps track IDs across frames, so each object keeps one ID
        results = model.track(frame, persist=True, classes=CLASSES, conf=0.4,
                              verbose=False, tracker="bytetrack.yaml")
        boxes = results[0].boxes

        if boxes.id is not None:
            for box in boxes:
                track_id = int(box.id.item())
                product_name = model.names[int(box.cls.item())]
                # count each track ID only once
                if track_id not in unique_objects:
                    unique_objects[track_id] = {
                        "id": track_id,
                        "product_name": product_name,
                        "first_seen_sec": round(frame_number / fps, 2),
                    }
                    print(track_id, product_name)

        annotated_frame = results[0].plot()
        writer.write(annotated_frame)
        if show:
            cv2.imshow("object tracking", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_number += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    counts = Counter(obj["product_name"] for obj in unique_objects.values())
    return {
        "video": os.path.basename(video_path),
        "total_unique_objects": len(unique_objects),
        "objects": list(unique_objects.values()),
        "counts": dict(counts),
        "annotated_video": annotated_path.replace(os.sep, "/"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="path to the input MP4")
    parser.add_argument("--show", action="store_true", help="show the tracking window")
    args = parser.parse_args()

    output = count_objects(args.video, show=args.show)
    print("counts:", output["counts"], "total:", output["total_unique_objects"])

    with open("output/output.json", "w") as f:
        json.dump(output, f, indent=4)
    print("saved output/output.json")
