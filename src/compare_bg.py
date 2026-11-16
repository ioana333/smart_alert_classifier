import cv2

PATH = "data/test.avi"
RESULTS_PATH = "results/mog2_vs_knn/"
HISTORY=50
VAR_THRESHOLD=16
DIST_TO_THRESHOLD=400.0
SHADOWS=True

WIDTH = 0.5
HEIGHT = 0.5


cap = cv2.VideoCapture(PATH)
mog2 = cv2.createBackgroundSubtractorMOG2(history=HISTORY, varThreshold=VAR_THRESHOLD, detectShadows=SHADOWS)
knn = cv2.createBackgroundSubtractorKNN(history=HISTORY, dist2Threshold=DIST_TO_THRESHOLD, detectShadows=SHADOWS)

i=0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.resize(frame, None, fx=WIDTH, fy=HEIGHT)
    m1 = mog2.apply(frame)
    m2 = knn.apply(frame)
    row = cv2.hconcat([frame, 
                       cv2.cvtColor(m1, cv2.COLOR_GRAY2BGR),
                       cv2.cvtColor(m2, cv2.COLOR_GRAY2BGR)])

    cv2.putText(row, f"cadru {i}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("original | MOG2 | KNN", row)
    if i in (30, 150, 300):
        cv2.imwrite(f"{RESULTS_PATH}compar_{i}_h50.png", row)
    i += 1

    if cv2.waitKey(30) == 27: #se apasa ESC
        break

cap.release()
cv2.destroyAllWindows()