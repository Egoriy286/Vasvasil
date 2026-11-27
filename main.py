# pip install pykalman numpy scipy matplotlib 
# Filter Kalman; Savitzky-Golay filter
import numpy as np; import matplotlib.pyplot as plt
from pykalman import KalmanFilter; from scipy.signal import savgol_filter

N = 500; sigma = 0.01;
t = np.linspace(0, 2*np.pi, N); x = np.sin(t); 
rng = np.random.default_rng(42)
noises = {'Uniform': rng.uniform(-sigma, sigma, N), 
          'Normal': rng.normal(0, sigma, N)}

for name, noise in noises.items():
    y = x + noise
    kf = KalmanFilter(transition_covariance=0.001,
                      observation_covariance=np.var(noise),
                      initial_state_mean=y[0])

    results = {'Noisy': y, 'Kalman': kf.filter(y)[0].ravel(), 
               'Savgol': savgol_filter(y, 31, 3)}
    plt.figure(figsize=(10, 4))
    plt.plot(t, x, 'k--', label='Exact')
    for method, u in results.items():
        error = np.linalg.norm(x-u) / np.linalg.norm(x)
        plt.plot(t, u, label=f'{method}: {error:.2%}',
                 alpha=0.3 if method == 'Noisy' else 1)

    plt.title(name); plt.legend(); plt.grid()

plt.show()
