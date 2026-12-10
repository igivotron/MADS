import numpy as np
import pandas as pd
from numpy.linalg import eigvals, det
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import fsolve, brentq
from scipy.integrate import solve_ivp

Roff = 122.8e3
MT = 3333
Gamma0Dt = 4.73e-5
C = 1.25e-13
Cp = 100e-12
Is = np.array([5, 10, 600, 1000, 2000]) * 1e-6

eps = 1e-12

def get_x_eq_log(u, I, Rp):
    k = 1 + (MT-1)*np.exp(2*u)
    beta = Roff/Rp
    return -I*I*Roff*u - Gamma0Dt*(k + beta)**2/k

def get_v_eq(x, I, Rp):
    k1 = (1 + (MT -1)*x*x)/Roff
    k2 = 1/Rp
    return I / (k1 + k2)

# def get_equilibrium_log(I, Rp):
#     u = brentq(get_x_eq_log, -1e12, -1e-15, args=(I,Rp), xtol=1e-14)
#     x_eq = np.exp(u)
#     v_eq = get_v_eq(x_eq, I, Rp)
#     return x_eq, v_eq

U_MIN = -400.0
def get_equilibrium_log(I, Rp):
    if get_x_eq_log(U_MIN, I, Rp) <= 0:           # root below e^-400: trivial equilibrium
        return np.nan, I / (1/Roff + 1/Rp)
    u = brentq(get_x_eq_log, U_MIN, -1e-15, args=(I, Rp), xtol=1e-14)
    x_eq = np.exp(u)
    return x_eq, get_v_eq(x_eq, I, Rp)

def get_equilibriums(Is, Rp):
    x_eq = np.zeros_like(Is)
    v_eq = np.zeros_like(Is)
    for i in range(len(Is)): x_eq[i], v_eq[i] = get_equilibrium_log(Is[i], Rp)
    return x_eq, v_eq


def get_jacobian(v, x, Rp):
    df1dx = -2 * (MT-1)*x*v/(Cp * Roff)
    df1dv = -(1+(MT-1)*x*x) / (Cp * Roff) - 1/(Cp * Rp)
    df2dx = (2*(MT-1)*x*v*v/Roff - Gamma0Dt/(x * np.log(1/x)**2))/C
    df2dv = 2*v * (1+(MT-1)*x*x) / (C*Roff)
    J = np.zeros((2, 2))
    J[0, 0] = df1dv
    J[0, 1] = df1dx
    J[1, 0] = df2dv
    J[1, 1] = df2dx
    return J

def get_eigenvalues(J):
    # Eigenvalues of a 2x2 matrix from trace and determinant.
    # More precise than eigvals() for small I, where the 2 eigenvalues differ by up to 1e16.
    # lambda = tr/2 * (1 +- sqrt(1 - 4 det/tr^2)), with r = det/tr^2 (avoid tr^2 : overflow)
    tr = np.trace(J)
    dt = det(J)
    r = (dt / tr) / tr
    if 1 - 4*r < 0:
        im = abs(tr)/2 * np.sqrt(4*r - 1)
        return np.array([tr/2 + 1j*im, tr/2 - 1j*im])
    big = tr/2 * (1 + np.sqrt(1 - 4*r))
    return np.array([big, dt/big])


# def trace_jacobian(I, Rp):
#     x_k, v_k = get_equilibrium_log(I, Rp)
#     return np.trace(get_jacobian(v_k, x_k, Rp))

def trace_jacobian(I, Rp):
    x_k, v_k = get_equilibrium_log(I, Rp)
    if np.isnan(x_k): return -np.inf                  
    return np.trace(get_jacobian(v_k, x_k, Rp))

def stability(J, rtol=1e-12):
    lam = eigvals(J)
    re, im = lam.real, lam.imag
    tol = rtol * np.max(np.abs(lam))

    attract_focus, rep_focus, center = 0, 0, 0
    attract_node, rep_node, saddle = 0, 0, 0
    non_hyper = 0

    complexe = np.max(np.abs(im)) > tol
    hyperbolic = bool(np.all(np.abs(re) > tol))

    if complexe:
        attract_focus = (re[0] < -tol)
        rep_focus = (re[0] > tol)
        center = not (attract_focus or rep_focus)
    else:
        attract_node = (np.all(re < -tol))
        rep_node = (np.all(re > tol))
        saddle =  (re.min() < -tol and re.max() > tol)
        non_hyper = not (attract_node + rep_node + saddle)

    attract_focus, rep_focus, center = bool(attract_focus), bool(rep_focus), bool(center)
    attract_node, rep_node, saddle, non_hyper = bool(attract_node), bool(rep_node), bool(saddle), bool(non_hyper)
    nature = "Attractive focus" * attract_focus + "Repelling focus" * rep_focus + "Center" * center + "Attractive node" * attract_node + "Repelling node" * rep_node + "Saddle" * saddle + "Non hyperbolic" * non_hyper
    print("valeurs propres: ", lam)
    print("hyperbolique: ", hyperbolic)
    print("nature: ", nature)
    print(" ")
    return lam, hyperbolic, nature

def get_nature(lam):
    re = lam.real
    im = lam.imag
    if np.max(np.abs(im)) > 0:
        if re[0] < 0:
            return "Attractive focus"
        elif re[0] > 0:
            return "Repelling focus"
        return "Center"
    if np.all(re < 0):
        return "Attractive node"
    if np.all(re > 0):
        return "Repelling node"
    return "Saddle"

def system(t, s, I, Rp):
    v, x = s
    x = np.clip(x, eps, 1-eps)
    k1 = (1 + (MT-1)*x*x)/Roff
    dv = (I - (k1 + 1/Rp)*v)/Cp
    dx = (k1*v*v - Gamma0Dt/np.log(1/x))/C
    return [dv, dx]

def trajectory(I, v0, x0, Rp, T=40e-6):
    sol = solve_ivp(system, [0, T], [v0, x0], args=(I, Rp), method="Radau", rtol=1e-8, atol=1e-12, dense_output=False)
    return sol

def get_spikes(sol):
    t, x = sol.t, sol.y[1]
    idx = np.where((x[:-1] < 0.5) & (x[1:] >= 0.5))[0]      # x crosses 0.5 upwards
    return t[idx]

def discriminant(I, Rp):
    x_k, v_k = get_equilibrium_log(I, Rp)
    J_k = get_jacobian(v_k, x_k, Rp)
    return (np.trace(J_k) / 2)**2 / det(J_k) - 1

def comput_Im(v, x):
    return (1 + (MT-1)*x*x)/ Roff * v

def vh(x):
    return np.sqrt(Roff / (1 + (MT-1)*x*x) * Gamma0Dt / np.log(1/x))


def get_hopf(I_grid, Rp, verbose=False):
    tr = np.array([trace_jacobian(I, Rp) for I in I_grid])      # one call per current
    out = []
    for k in range(len(I_grid) - 1):
        if np.sign(tr[k]) != np.sign(tr[k + 1]):
            I_h = brentq(trace_jacobian, I_grid[k], I_grid[k + 1], args=(Rp,), xtol=1e-16)
            _, v_h = get_equilibrium_log(I_h, Rp)
            out.append((I_h, v_h))
    if len(out) < 2:
        return np.nan, np.nan, np.nan, np.nan                   # no pair of Hopf found
    out.sort()
    (Ic1, vc1), (Ic2, vc2) = out[0], out[-1]
    if verbose:
        print(f"Rp = {Rp/1e3:.0f} kOhm: Ic1 = {Ic1*1e6:.3f} uA, Ic2 = {Ic2*1e6:.2f} uA")
    return Ic1, vc1, Ic2, vc2

### PROJECT ###
def make_test_image(n=16):
    r = np.linspace(0.1, 1.0, n)
    img = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            # dégradé R et G en diagonale, B en damier
            img[i, j] = [r[i], r[n-1-j], 0.15 + 0.85*((i+j) % 2)]
    return img   # valeurs dans [0, 1]

def make_test_line(n=16):
    img = np.zeros((n, 1, 3))
    t = np.linspace(0.0, 1.0, n)
    for i in range(n):
        red = 1.0 - t[i]
        green = 0.0
        blue = t[i]
        img[i, 0] = [red, green, blue]
    return img

def make_bw_line(n):
    img = np.zeros((n, 1, 1))
    t = np.linspace(0.0, 1.0, n)
    for i in range(n):
        img[i, 0] = t[i]
    return img

def plot_img(img, img_back, bw=0):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    if bw:
        ax[0].imshow(img, cmap='gray', vmin=0, vmax=1)
        ax[1].imshow(img_back, cmap='gray', vmin=0, vmax=1)
    ax[0].imshow(img, vmin=0, vmax=1)
    ax[1].imshow(img_back, vmin=0, vmax=1)

    ax[0].set_title("Originale")
    ax[1].set_title("Reconstruite")
    for a in ax: a.axis("off")

    plt.tight_layout()
    plt.savefig("reconstruction.pdf")
    plt.show()

def intensity_to_current(img, Imin, Imax):
    return Imin + img * (Imax - Imin)

def linear_freq_to_current(freqs, von, voff):
    return Cp * (von - voff) * freqs

def current_to_intensity(I_back, Imin, Imax):
    img_back = (I_back - Imin) / (Imax - Imin)
    return np.clip(img_back, 0, 1) 

def compute_spikes_freq(spikes):
    spikes = spikes[1:]
    if len(spikes) < 3: return 0
    # return 1 / np.mean(np.diff(spikes[1:]))
    return 1 / np.mean(np.diff(spikes))

def save_csv(fname, img, img_back, I_pixels, I_back, f_pixels):
    i, j, c = np.indices(img.shape)
    df = pd.DataFrame({
        "i": i.ravel(), "j": j.ravel(), "c": c.ravel(),
        "intensity_initial": img.ravel(),
        "I_initial_uA": I_pixels.ravel() * 1e6,
        "f_MHz": f_pixels.ravel() / 1e6,
        "I_final_uA": I_back.ravel() * 1e6,
        "intensity_final": img_back.ravel(),
    })
    df["error_uA"] = df["I_final_uA"] - df["I_initial_uA"]
    df.to_csv(fname, index=False)
    return df

def save_csv_color(fname, img, img_back, I_pixels, I_back, f_pixels):
    i, j, c = np.indices(img.shape)
    img_R, img_G, img_B = 0, 0, 0
    df = pd.DataFrame({
        "i": i.ravel(), "j": j.ravel(), "c": c.ravel(),
        "intensity_initial": img.ravel(),
        "I_initial_uA": I_pixels.ravel() * 1e6,
        "f_MHz": f_pixels.ravel() / 1e6,
        "I_final_uA": I_back.ravel() * 1e6,
        "intensity_final": img_back.ravel(),
    })
    df["error_uA"] = df["I_final_uA"] - df["I_initial_uA"]
    df.to_csv(fname, index=False)
    return df


Rp = 1e4
I_grid = np.logspace(np.log10(2e-6), np.log10(3e-3), 1500)
Ic1, vc1, Ic2, vc2 = get_hopf(I_grid, Rp)
T_obs = 10e-6

Imin = Ic1 * 1.1
Imax = Ic2 * 0.9
v_on = 1.007
v_off = 0.08
n = 2

img = make_test_image(n=8)
I_pixels = intensity_to_current(img, Imin, Imax)
f_pixels = np.zeros_like(img)
print("Image created")

for i in range(img.shape[0]):
    for j in range(img.shape[1]):
        for c in range(img.shape[2]):
            Ip = I_pixels[i, j, c]
            traj = trajectory(Ip, 0.5, 1e-6, Rp,T_obs)
            spikes = get_spikes(traj)
            f_pixels[i, j, c] = compute_spikes_freq(spikes)
            print(i, j, c, f_pixels[i, j, c], Ip)

print("Frequency acquired")

I_back = linear_freq_to_current(f_pixels, v_on, v_off)
print("Freq to current")
img_back = current_to_intensity(I_back, Imin, Imax)
print("Current to intensity")

plot_img(img, img_back)

save_csv("img0_bw10_Rp10k.csv", img, img_back, I_pixels, I_back, f_pixels)

