import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.fft import fft, ifft, fftfreq

# ------------------------
# Parameters
# ------------------------
N = 2048
t = np.linspace(-2e-9, 2e-9, N)
dt = t[1] - t[0]

tau = 0.1e-9
E_in = np.exp(-t**2 / (2*tau**2))
E_freq = fft(E_in)

# Frequency grid
f = fftfreq(N, dt)
omega = 2*np.pi*f
omega_B = 2*np.pi*3e8/1550e-9

# ------------------------
# System parameters
# ------------------------
L_total = 0.02  # 2 cm total
n_steps = 50
z = np.linspace(0, L_total, n_steps)

# Fiber dispersion
beta2 = 20e-27

# CFBG
chirp_rate = 1e9

# NIM
kappa = 5e-10

# ------------------------
# Compute pulses at each step
# ------------------------
E_fiber_steps = []
E_CFBG_steps = []
E_CFBG_NIM_steps = []

for zi in z:
    # Fiber only
    H_fiber = np.exp(-1j * 0.5 * beta2 * (omega - omega_B)**2 * zi)
    E_f = np.real(ifft(E_freq * H_fiber))
    E_fiber_steps.append(E_f)

    # Fiber + CFBG
    H_CFBG = np.exp(-1j * chirp_rate * (omega - omega_B) * (zi/L_total))
    E_c = np.real(ifft(E_freq * H_CFBG))
    E_CFBG_steps.append(E_c)

    # Fiber + CFBG + NIM
    H_NIM = np.exp(-1j * kappa * (omega - omega_B)**2 * (zi/L_total))
    E_cn = np.real(ifft(E_freq * H_CFBG * H_NIM))
    E_CFBG_NIM_steps.append(E_cn)

# ------------------------
# Animation
# ------------------------
fig, ax = plt.subplots(figsize=(10,5))
ax.set_xlim(t[0]*1e9, t[-1]*1e9)
all_data = E_fiber_steps + E_CFBG_steps + E_CFBG_NIM_steps
ax.set_ylim(1.2*np.min(all_data), 1.2*np.max(all_data))
ax.set_xlabel('Time (ns)')
ax.set_ylabel('Amplitude')
ax.set_title('Pulse Shape Evolution Along Propagation')
ax.grid(True)

line1, = ax.plot([], [], 'b-', label='Fiber only')
line2, = ax.plot([], [], 'g-', label='Fiber + CFBG')
line3, = ax.plot([], [], 'r-', label='Fiber + CFBG + NIM')
ax.legend()

def animate(i):
    line1.set_data(t*1e9, E_fiber_steps[i])
    line2.set_data(t*1e9, E_CFBG_steps[i])
    line3.set_data(t*1e9, E_CFBG_NIM_steps[i])
    ax.set_title(f'Pulse Shape Evolution at z = {z[i]*1e3:.2f} mm')
    return line1, line2, line3

ani = FuncAnimation(fig, animate, frames=n_steps, interval=100, blit=False)
plt.show()
