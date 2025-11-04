import numpy as np
from scipy.optimize import curve_fit
from scipy.constants import Rydberg, alpha  # True values
import matplotlib.pyplot as plt

# Golden ratio
phi = (1 + np.sqrt(5)) / 2

# Exact ϕ-α formula (Heyrovska extension)
alpha_inv_phi = 360 * phi**-2 - 2 * phi**-3 + (3 * phi)**-5
alpha_phi = 1 / alpha_inv_phi
print(f"ϕ-α formula: 1/α ≈ {alpha_inv_phi:.6f} (true 1/α={1/alpha:.6f}, error {abs(alpha_inv_phi - 1/alpha)/ (1/alpha) * 100:.8f}%)")

# Rydberg series n=1 to 20
n = np.arange(1, 21)
E_ryd = -Rydberg / n**2  # Wavenumbers (m^{-1})

# ϕ-modulated fit: E_n ≈ -R / (n + amp sin(2π n / ϕ))^2
def phi_ryd_fit(n, R, amp):
    return -R / (n + amp * np.sin(2 * np.pi * n / phi))**2

# Fit (bounds for stability)
popt, pcov = curve_fit(phi_ryd_fit, n, E_ryd, p0=[Rydberg, 0.1], bounds=([Rydberg*0.99, -1], [Rydberg*1.01, 1]))
R_fit, amp_fit = popt
print(f"ϕ-Rydberg fit: R={R_fit:.2f} (true {Rydberg:.2f}, error {abs(R_fit - Rydberg)/Rydberg * 100:.6f}%), amp={amp_fit:.6f}")

# Helium hyperfine tie (21cm = 1420 MHz ≈ α^4 * Rydberg * corrections; ϕ overtone)
f_he = 1420.405751768  # MHz
f_phi = f_he * phi**-2  # Golden-scaled "sub-harmonic"
print(f"He hyperfine: 1420 MHz; ϕ-scaled: {f_phi:.3f} MHz (overtone resonance)")

# Plot with fallback residuals subplot
fig, (ax, axins) = plt.subplots(1, 2, figsize=(12, 5))
ax.plot(n, E_ryd * 1e-7, 'o-', label='Rydberg Series (x10^{-7})')  # Scaled for view
ax.plot(n, phi_ryd_fit(n, *popt) * 1e-7, '--', label=f'ϕ-Fit (amp={amp_fit:.3f})')
ax.legend()
ax.set_title(f'ϕ-Modulated Rydberg: α Tie via 1/α={alpha_inv_phi:.0f}')

residuals = (E_ryd - phi_ryd_fit(n, *popt)) / E_ryd
axins.plot(n, residuals * 100, 'r.')
axins.set_title('Residuals (%)')
axins.set_xlabel('n')
axins.set_ylabel('Error')
axins.grid(True)

# ... (your full code up to plt.tight_layout())

plt.tight_layout()
plt.savefig('rydberg_phi_fit.png', dpi=300, bbox_inches='tight')  # Ensures full plot saves
# plt.show()  # Comment out to avoid Tk hang

print("Plot saved as 'rydberg_phi_fit.png'—open in viewer.")