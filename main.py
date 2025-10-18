import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq
import pandas as pd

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
chirp_rate = 1e9  # CFBG
kappa = 5e-10     # NIM

# ------------------------
# Function definitions
# ------------------------
def rms_width(E, t):
    E_norm = E/np.max(E)
    t_mean = np.sum(t * E_norm**2) / np.sum(E_norm**2)
    return np.sqrt(np.sum((t - t_mean)**2 * E_norm**2) / np.sum(E_norm**2))

def pulse_energy(E, dt):
    return np.sum(np.abs(E)**2) * dt

def rms_spectral_width(E, dt):
    E_freq = fft(E)
    E_spec = np.abs(E_freq/len(E))
    freq = fftfreq(len(E), dt)
    f_mean = np.sum(freq * E_spec**2) / np.sum(E_spec**2)
    width = np.sqrt(np.sum((freq - f_mean)**2 * E_spec**2) / np.sum(E_spec**2))
    return width

# ------------------------
# Store data
# ------------------------
E_CFBG_steps = []
E_CFBG_NIM_steps = []

width_CFBG = []
width_CFBG_NIM = []

peak_CFBG = []
peak_CFBG_NIM = []

energy_CFBG = []
energy_CFBG_NIM = []

# ------------------------
# Generate pulses along propagation
# ------------------------
for zi in z:
    # CFBG only
    H_CFBG = np.exp(-1j * chirp_rate * (omega - omega_B) * (zi/L_total))
    E_c = np.real(ifft(E_freq * H_CFBG))
    E_CFBG_steps.append(E_c)
    width_CFBG.append(rms_width(E_c, t))
    peak_CFBG.append(np.max(np.abs(E_c)))
    energy_CFBG.append(pulse_energy(E_c, dt))

    # CFBG + NIM
    H_NIM = np.exp(-1j * kappa * (omega - omega_B)**2 * (zi/L_total))
    E_cn = np.real(ifft(E_freq * H_CFBG * H_NIM))
    E_CFBG_NIM_steps.append(E_cn)
    width_CFBG_NIM.append(rms_width(E_cn, t))
    peak_CFBG_NIM.append(np.max(np.abs(E_cn)))
    energy_CFBG_NIM.append(pulse_energy(E_cn, dt))

# ------------------------
# Time-Bandwidth Product (TBP)
# ------------------------
TBP_CFBG = [rms_width(E, t) * rms_spectral_width(E, dt) for E in E_CFBG_steps]
TBP_CFBG_NIM = [rms_width(E, t) * rms_spectral_width(E, dt) for E in E_CFBG_NIM_steps]

# Optional: print final TBP comparison
print(f"Final TBP CFBG only: {TBP_CFBG[-1]:.4e} s*Hz")
print(f"Final TBP CFBG + NIM: {TBP_CFBG_NIM[-1]:.4e} s*Hz")

# ------------------------
# Plot RMS pulse width vs distance
# ------------------------
plt.figure(figsize=(8,4))
plt.plot(z*1e3, np.array(width_CFBG)*1e9, label='CFBG only')
plt.plot(z*1e3, np.array(width_CFBG_NIM)*1e9, label='CFBG + NIM')
plt.xlabel('Propagation distance (mm)')
plt.ylabel('RMS Pulse Width (ns)')
plt.title('Pulse Width Evolution')
plt.grid(True)
plt.legend()
plt.show()

# ------------------------
# Plot Peak Amplitude vs distance
# ------------------------
plt.figure(figsize=(8,4))
plt.plot(z*1e3, peak_CFBG, label='CFBG only')
plt.plot(z*1e3, peak_CFBG_NIM, label='CFBG + NIM')
plt.xlabel('Propagation distance (mm)')
plt.ylabel('Peak Amplitude')
plt.title('Pulse Peak Amplitude')
plt.grid(True)
plt.legend()
plt.show()

# ------------------------
# Plot Pulse Energy vs distance
# ------------------------
plt.figure(figsize=(8,4))
plt.plot(z*1e3, energy_CFBG, label='CFBG only')
plt.plot(z*1e3, energy_CFBG_NIM, label='CFBG + NIM')
plt.xlabel('Propagation distance (mm)')
plt.ylabel('Pulse Energy (normalized)')
plt.title('Pulse Energy')
plt.grid(True)
plt.legend()
plt.show()

# ------------------------
# Plot Spectral Intensity at final distance
# ------------------------
spectrum_CFBG = np.abs(fft(E_CFBG_steps[-1]))**2
spectrum_CFBG_NIM = np.abs(fft(E_CFBG_NIM_steps[-1]))**2

plt.figure(figsize=(8,4))
plt.plot(f*1e-12, spectrum_CFBG/np.max(spectrum_CFBG), label='CFBG only')
plt.plot(f*1e-12, spectrum_CFBG_NIM/np.max(spectrum_CFBG_NIM), label='CFBG + NIM')
plt.xlabel('Frequency (THz)')
plt.ylabel('Normalized Spectral Intensity')
plt.title('Final Pulse Spectrum')
plt.grid(True)
plt.legend()
plt.show()

# ------------------------
# Plot TBP vs distance
# ------------------------
plt.figure(figsize=(8,4))
plt.plot(z*1e3, TBP_CFBG, label='CFBG only')
plt.plot(z*1e3, TBP_CFBG_NIM, label='CFBG + NIM')
plt.xlabel('Propagation distance (mm)')
plt.ylabel('Time-Bandwidth Product (s*Hz)')
plt.title('TBP Evolution Along Propagation')
plt.grid(True)
plt.legend()
plt.show()

# ------------------------
# Summary Table
# ------------------------
summary = pd.DataFrame({
    'Metric': ['RMS Pulse Width (ns)', 'Peak Amplitude', 'Pulse Energy (normalized)', 'TBP (s*Hz)'],
    'CFBG Only': [width_CFBG[-1]*1e9, peak_CFBG[-1], energy_CFBG[-1]/energy_CFBG[0], TBP_CFBG[-1]],
    'CFBG + NIM': [width_CFBG_NIM[-1]*1e9, peak_CFBG_NIM[-1], energy_CFBG_NIM[-1]/energy_CFBG_NIM[0], TBP_CFBG_NIM[-1]],
    'Improvement (%)': [
        (width_CFBG[-1] - width_CFBG_NIM[-1])/width_CFBG[-1]*100,
        (peak_CFBG_NIM[-1] - peak_CFBG[-1])/peak_CFBG[-1]*100,
        (energy_CFBG_NIM[-1] - energy_CFBG[-1])/energy_CFBG[-1]*100,
        (TBP_CFBG[-1] - TBP_CFBG_NIM[-1])/TBP_CFBG[-1]*100
    ]
})

print(summary)
