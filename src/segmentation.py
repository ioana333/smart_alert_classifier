import os

import cv2
import numpy as np


VIDEO = "data/test.avi"
FRAME_INDEX = 100
RESULTS_PATH = "results/segmentation/"

GRABCUT_RECT = (580, 145, 50, 100)  # dreptunghi pentru GrabCut


def load_frame(video_path, index):
    
    # deschidere videoclip
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit("path not found")

    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok: 
        raise RuntimeError(f"Cannot read frame {index}")
    
    return frame

def save(name, image):
    os.makedirs(RESULTS_PATH, exist_ok=True)
    cv2.imwrite(os.path.join(RESULTS_PATH, name), image)



# -----------------------------------------------------

def otsu(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask

def adaptive(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

def canny_contours(frame, gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = frame.copy()
    cv2.drawContours(out, contours, -1, (0, 255, 0), 1)
    return edges, out, len(contours)

def kmeans_color(frame, k=3):
    data = frame.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(np.uint8)
    return centers[labels.flatten()].reshape(frame.shape)


#---------------------------------------------------------

def watershed(frame, gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    n, markers = cv2.connectedComponents(sure_fg) 
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(frame.copy(), markers)
    out = frame.copy()
    out[markers == -1] = (0, 0, 255)
    return out, n-1

def grabcut(frame, rect):
    mask = np.zeros(frame.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(frame, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    keep = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    return frame * keep[:, :, None]

#----------------------------------------------------------

def main():
    frame = load_frame(VIDEO, FRAME_INDEX)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    save("00_frame.png", frame)

    save("01_otsu.png", otsu(gray))

    save("02_adaptive.png", adaptive(gray))

    edges, contoured, n = canny_contours(frame, gray)
    save("03_canny.png", edges)
    save("03_canny_contoures.png", contoured)
    print(f"Canny: {n} contoures")

    for k in [3, 5, 2]:
        save(f"04_kmeans_k{k}.png", kmeans_color(frame, k))

    ws, n_seeds = watershed(frame, gray)
    save("05_watershed.png", ws)
    print(f"Watershed: {n_seeds} objects")

    x, y, w, h = GRABCUT_RECT
    h_img, w_img = frame.shape[:2]
    rect = (x, y, min(w, w_img - x - 1), min(h, h_img - y - 1))
    save("06_grabcut.png", grabcut(frame, rect))

    print("FINISH")



if __name__ == "__main__":
    main()