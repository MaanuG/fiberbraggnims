import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq

# ------------------------
# Parameters
# ------------------------
N = 2048
t = np.linspace(-2e-9, 2e-9, N)
dt = t[1] - t[0]

# Input Gaussian pulse
tau = 0.1e-9  # Pulse width (FWHM ~ 2.355*tau)
E_in = np.exp(-t**2 / (2*tau**2))

# Frequency grid
f = fftfreq(N, dt)
omega = 2 * np.pi * f
E_freq = fft(E_in)

# ------------------------
# Fiber-only parameters (dispersive propagation)
# ------------------------
# For simplicity, model fiber as linear dispersion: beta2
beta2 = 20e-27  # s^2/m, typical SMF value
L_fiber = 0.02  # 2 cm fiber

H_fiber = np.exp(-1j * 0.5 * beta2 * (omega - 2*np.pi*3e8/1550e-9)**2 * L_fiber)
E_fiber = np.real(ifft(E_freq * H_fiber))

# ------------------------
# CFBG parameters
# ------------------------
chirp_rate = 1e9
H_CFBG = np.exp(-1j * chirp_rate * (omega - 2*np.pi*3e8/1550e-9))
E_CFBG = np.real(ifft(E_freq * H_CFBG))

# ------------------------
# NIM layer parameters
# ------------------------
kappa = 5e-10
H_NIM = np.exp(-1j * kappa * (omega - 2*np.pi*3e8/1550e-9)**2)
E_CFBG_NIM = np.real(ifft(E_freq * H_CFBG * H_NIM))

# ------------------------
# Compute pulse widths (RMS)
# ------------------------
def pulse_width(E, t):
    E_norm = E/np.max(E)
    t_mean = np.sum(t * E_norm**2) / np.sum(E_norm**2)
    width = np.sqrt(np.sum((t - t_mean)**2 * E_norm**2) / np.sum(E_norm**2))
    return width

width_fiber = pulse_width(E_fiber, t)
width_CFBG = pulse_width(E_CFBG, t)
width_CFBG_NIM = pulse_width(E_CFBG_NIM, t)
width_input = pulse_width(E_in, t)

# Pulse compression ratios
compression_CFBG = width_input / width_CFBG
compression_CFBG_NIM = width_input / width_CFBG_NIM

# ------------------------
# Figure 1: Time-domain pulses
# ------------------------
plt.figure(figsize=(10,5))
plt.plot(t*1e9, E_in, label='Input Pulse')
plt.plot(t*1e9, E_fiber, label='Fiber only')
plt.plot(t*1e9, E_CFBG, label='Fiber + CFBG')
plt.plot(t*1e9, E_CFBG_NIM, label='Fiber + CFBG + NIM')
plt.xlabel('Time (ns)')
plt.ylabel('Amplitude')
plt.title('Pulse Shapes Comparison')
plt.legend()
plt.grid()
plt.show()

# ------------------------
# Figure 2: Spectral intensity
# ------------------------
plt.figure(figsize=(10,5))
plt.plot(f*1e-12, np.abs(E_freq)**2, label='Input Spectrum')
plt.plot(f*1e-12, np.abs(fft(E_fiber))**2, label='Fiber only')
plt.plot(f*1e-12, np.abs(fft(E_CFBG))**2, label='Fiber + CFBG')
plt.plot(f*1e-12, np.abs(fft(E_CFBG_NIM))**2, label='Fiber + CFBG + NIM')
plt.xlabel('Frequency (THz)')
plt.ylabel('Spectral Intensity')
plt.title('Spectral Intensity Comparison')
plt.legend()
plt.grid()
plt.show()

# ------------------------
# Print pulse widths and compression ratios
# ------------------------
print(f"Input pulse width: {width_input*1e9:.3f} ns")
print(f"Fiber only width: {width_fiber*1e9:.3f} ns")
print(f"Fiber + CFBG width: {width_CFBG*1e9:.3f} ns (Compression ratio: {compression_CFBG:.2f})")
print(f"Fiber + CFBG + NIM width: {width_CFBG_NIM*1e9:.3f} ns (Compression ratio: {compression_CFBG_NIM:.2f})")
