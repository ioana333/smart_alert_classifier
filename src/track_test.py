import os
import cv2

from ultralytics import YOLO

VIDEO = "data/test.avi"
OUT = "results/tracking/vtest_track.mp4"
RESULT_PATH = "results/tracking"

model = YOLO("yolo26n.pt")

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model.track(frame, persist = True, classes=[0], tracker="bytetrack.yaml", verbose=False)
    out.write(results[0].plot())

cap.release()
out.release()
print("FINISH", OUT)