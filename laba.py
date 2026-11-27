import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

class KalmanFilter:
    def __init__(self, Q=0.001, R=0.01, P=1.0):
        self.Q, self.R, self.P = Q, R, P

    def filter(self, y):
        x, P = y[0], self.P
        result = np.empty_like(y, dtype=float)

        for k, z in enumerate(y):
            # Предсказание
            P += self.Q

            # Коррекция
            K = P / (P + self.R)
            x += K * (z - x)
            P *= 1 - K

            result[k] = x

        return result


N = 500; sigma = 0.01
t = np.linspace(0, 2*np.pi, N); x = np.sin(t)
rng = np.random.default_rng(42)

noises = {'Uniform': rng.uniform(-sigma, sigma, N),
          'Normal': rng.normal(0, sigma, N)}

for name, noise in noises.items():
    y = x + noise
    kf = KalmanFilter(Q=0.001, R=np.var(noise))

    results = {'Noisy': y,
               'Kalman': kf.filter(y),
               'Savgol': savgol_filter(y, 31, 3)}

    plt.figure(figsize=(10, 4))
    plt.plot(t, x, 'k--', label='Exact')

    for method, u in results.items():
        error = np.linalg.norm(x-u) / np.linalg.norm(x)
        plt.plot(t, u, label=f'{method}: {error:.2%}',
                 alpha=0.3 if method == 'Noisy' else 1)

    plt.title(name); plt.legend(); plt.grid()

plt.show()
