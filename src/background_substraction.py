import os
import time

import cv2
import numpy as np

METHODS = ("mog2", "knn", "diff", "avg")
PATH = "data/test.avi"
RESULTS_PATH = "results/bg_substraction_comparations/"

HISTORY=50
VAR_THRESHOLD=16
DIST_TO_THRESHOLD=400.0
SHADOWS=True


class FrameDiff:
    """Frame differencing: scade cadrul anterior din cel curent"""

    def __init__(self, thresh=25):
        self.thresh = thresh
        self.prev = None

    def apply(self, frame):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev is None:
            self.prev = gray
            return np.zeros_like(gray)

        diff = cv2.absdiff(gray, self.prev)
        self.prev = gray
        _, mask = cv2.threshold(diff, self.thresh, 255, cv2.THRESH_BINARY)
        return mask

class RunningAverage:
    """Running average: fundalul este o medie care se actualizeaza incet"""

    def __init__(self, alpha=0.02, thresh=25):
        self.alpha = alpha
        self.thresh = thresh
        self.bg = None

    def apply(self, frame):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.bg is None:
            self.bg = gray.astype("float32")
            return np.zeros_like(gray)
        
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.bg))
        cv2.accumulateWeighted(gray, self.bg, self.alpha)
        _, mask = cv2.threshold(diff, self.thresh, 255, cv2.THRESH_BINARY)
        return mask

def make_substractor(method):
    if method == "mog2":
        return cv2.createBackgroundSubtractorMOG2(history=HISTORY, varThreshold=VAR_THRESHOLD, detectShadows=SHADOWS)
    if method == "knn":
        return cv2.createBackgroundSubtractorKNN(history=HISTORY, dist2Threshold=DIST_TO_THRESHOLD, detectShadows=SHADOWS)
    if method == "diff":
        return FrameDiff()
    if method == "avg":
        return RunningAverage()
    raise ValueError(f"Unknown method: {method}\nCHOOSE: {METHODS}")


def clean_mask(mask):
    # 1) eliminam umbrele
    _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

    # 2) deschidere 3x3 pentru a elimina zgomotul
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    # 3) inchidere 5x5 ca sa umplem gaurile
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return mask


def find_boxes(mask, min_area=500):
    contours, _= cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > min_area]


def process_video(video_path, method, out_path=None, min_area=500):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    substractor = make_substractor(method)
    frames = 0
    t_apply = 0.0
    t_total = 0.0
    n_boxes = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        mask = substractor.apply(frame)
        t1 = time.perf_counter()
        mask = clean_mask(mask)
        boxes = find_boxes(mask, min_area)
        t2 = time.perf_counter()

        t_apply += t1 - t0
        t_total += t2 - t0
        n_boxes += len(boxes)
        frames += 1

        if writer is not None:
            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 3)
                writer.write(frame)

    cap.release()
    if writer is not None:
        writer.release()

    if frames == 0:
        raise RuntimeError("The video has no frames")

    return{
        "metoda": method,
        "cadre": frames,
        "ms_apply": 1000 * t_apply / frames,
        "ms_total": 1000 * t_total / frames,
        "boxes_pe_cadru":  n_boxes / frames,
    }





if __name__ == "__main__":
    video = PATH
    rezults = []
    
    for m in METHODS:
        print(f"process with {m}...")
        rezults.append(process_video(video, m, f"{RESULTS_PATH}out_{m}.mp4"))

    print(f"\n{'metoda':8}\n{'cadre':>6}\n{'ms apply':>9}\n{'ms total':>9}\n{'casete/cadru':>13}")

    for r in rezults:
        print(f"{r['metoda']:8} {r['cadre']:6d} {r['ms_apply']:9.2f} {r['ms_total']:9.2f} {r['boxes_pe_cadru']:13.2f}")



    