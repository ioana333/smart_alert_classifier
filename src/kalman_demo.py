
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(0)

RESULTS = "results/kalman_demo/"

#---------------------------------------------
# traiectoria adevarata + masuratori cu zgomot
#---------------------------------------------

N = 100
i = np.arange(N)
x_true = 5.0 * i
y_true = 50 + 20 * np.sin(x_true/20)

SIGMA = 8.0
x_means = x_true + np.random.normal(0, SIGMA, N)
y_means = y_true + np.random.normal(0, SIGMA, N)


#---------------------------------------------
# kalaman filter
#---------------------------------------------

#stare = [x, y, vx, vy] (4), measurment = [x, y] (2)
kf = cv2.KalmanFilter(4, 2)

# F: pozitie_noua = pozitie_veche + viteza * dt (dt = 1, viteza constanta)
kf.transitionMatrix = np.array([[1, 0, 1, 0],
                               [0, 1, 0, 1],
                               [0, 0, 1, 0],
                               [0, 0, 0, 1]], dtype=np.float32)

# H: din stare avem x si y, nu si viteza 
kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                 [0, 1, 0, 0]], dtype=np.float32)

# Q: cat de mult ne asteptam ca miscarea reala sa difere
# mare = filtrul are incredere mai mult in masuratori
# mic = mai mult in model
Q_VAL = 1.0
kf.processNoiseCov = np.eye(4, dtype=np.float32) * Q_VAL

# R: cat de zgomotoasa e masuratoarea = abaterea^2 = 8^2 = 64
kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * SIGMA ** 2

# P: cat de nesiguri suntem la inceput
kf.errorCovPost = np.eye(4, dtype=np.float32) * 100

# starea de start: prima masuratoare, viteza necunoscuta (0)
kf.statePost = np.array([[x_means[0]], [y_means[0]], [0], [0]], dtype=np.float32)


#--------------------------------------------------------
# predictie + corectie la fiecare pas
#--------------------------------------------------------

x_est = np.zeros(N)
y_est = np.zeros(N)
for k in range(N):
    kf.predict()    #unde ar trebui sa fie
    z = np.array([[x_means[k]], [y_means[k]]], dtype=np.float32)
    est = kf.correct(z)     #corecturi dupa masuratoare
    x_est[k] = est[0, 0]
    y_est[k] = est[1, 0]

#--------------------------------------------------------
# grafic + erori
#--------------------------------------------------------
def rmse(xa, ya, xb, yb, start=10):
    #in primii 10 pasi filtrul inca invata vitezele, deci ignoram
    d = (xa - xb)**2 + (ya - yb)**2
    return float(np.sqrt(np.mean(d[start:])))

print(f"eroare masuratori vs adevarat: {round(rmse(x_means, y_means, x_true, y_true))} px")
print(f"eroare estimare vs adevarat: {round(rmse(x_est, y_est, x_true, y_true))} px")

plt.figure(figsize=(10, 5))
plt.plot(x_true, y_true, "k-", label="adevarat")
plt.plot(x_means, y_means, "r", alpha=0.6, label="masurat (cu zgomot)")
plt.plot(x_est, y_est, "b-", linewidth=2, label="estimat (Kalman)")
plt.xlabel("x (px)")
plt.ylabel("y (px)")
plt.title("Filtrul Kalman pe date sintetice")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"{RESULTS}synthetic_QVAL_{Q_VAL}.png", dpi=150, bbox_inches="tight")
print("FINISH")
