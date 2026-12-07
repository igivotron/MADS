import numpy as np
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


Rp = 315e3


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

def get_spikes(sol, T=-1):
    t = sol.t[:T]
    x = sol.y[1][:T]
    spikes = []
    for i in range(len(x) - 1):
        # 0.5 is taken arbitrarily (and we can see in graphs) + 0.5 is more metallic than insulating
        if x[i] < 0.5 and x[i + 1] >= 0.5:
            spikes.append(t[i])
    return np.array(spikes)

def discriminant(I, Rp):
    x_k, v_k = get_equilibrium_log(I, Rp)
    J_k = get_jacobian(v_k, x_k, Rp)
    return (np.trace(J_k) / 2)**2 / det(J_k) - 1

def comput_Im(v, x):
    return (1 + (MT-1)*x*x)/ Roff * v

def vh(x):
    return np.sqrt(Roff / (1 + (MT-1)*x*x) * Gamma0Dt / np.log(1/x))

##########
##  Q2. ##
##########
# x_eq, v_eq = get_equilibriums(Is, Rp)

# for i in range(len(Is)):
#     print(f"I = {Is[i]*1e6:.0f} uA")
#     stability(get_jacobian(v_eq[i], x_eq[i], Rp))


##########
##  Q3  ##
##########
# print("Q3:\n")

# I0 = 5e-6
# I1 = 20e-6
# v0 = 0.5
# x0 = 1e-6

# traj0 = trajectory(I0, v0, x0, Rp, T=60e-6)
# traj1 = trajectory(I1, v0, x0, Rp, T=60e-6)

# # For x is between [1, eps] (The same tehod like Q2)
# x_traj0 = np.clip(traj0.y[1], eps, 1)
# x_traj1 = np.clip(traj1.y[1], eps, 1)


# plt.figure(figsize=(7, 4.5))
# plt.plot(x_traj1, traj1.y[0], lw=1, label=f"I = {I1*1e6:.0f} µA")
# plt.plot(x_traj0, traj0.y[0], lw=1, linestyle="--", label=f"I = {I0*1e6:.0f} µA")
# plt.plot(x0, v0, "k.", ms=8, label="initial condition")
# plt.xscale("log")
# plt.xlabel("x"); plt.ylabel("v (V)")
# plt.grid(alpha=0.3); plt.legend()
# plt.tight_layout()
# plt.savefig(f"q3_plane_Rp{Rp:.0e}.pdf")
# # plt.show()


# fig, axes = plt.subplots(1, 2, figsize=(10, 4))
# axes[0].plot(traj1.t * 1e6, traj1.y[0], label=f"I = {I1*1e6:.0f} µA")
# axes[0].plot(traj0.t * 1e6, traj0.y[0], linestyle="--", label=f"I = {I0*1e6:.0f} µA")
# axes[1].plot(traj1.t * 1e6, x_traj1, label=f"I = {I1*1e6:.0f} µA")
# axes[1].plot(traj0.t * 1e6, x_traj0, linestyle="--", label=f"I = {I0*1e6:.0f} µA")
# axes[0].set(xlabel="t (µs)", ylabel="v (V)")
# axes[1].set(xlabel="t (µs)", ylabel="x", yscale="log")
# for ax in axes: ax.grid(alpha=0.3); ax.legend()
# fig.tight_layout()
# fig.savefig(f"q3_time_{Rp:.0e}.pdf")
# # plt.show()


##########
##  Q4  ##
##########
# print("Q4:\n")

# spikes_20 = get_spikes(traj1)
# cycle = traj1.t > spikes_20[1]
# v_cycle = traj1.y[0][cycle]
# x_cycle = np.clip(traj1.y[1][cycle], eps, 1)
# im_cycle = comput_Im(v_cycle, x_cycle)


# x_grid = np.logspace(-300, np.log10(1 - 1e-9), 20000)
# v_part1 = vh(x_grid)
# i_part1 = comput_Im(v_part1, x_grid)
# # attracting if vh is increasing in x, repelling otherwise
# attract_part1 = np.zeros(len(x_grid), dtype=bool)
# for k in range(len(x_grid) - 1):
#     attract_part1[k] = v_part1[k + 1] > v_part1[k]

# plt.figure(figsize=(7, 4.5))
# plt.plot(v_part1[attract_part1], i_part1[attract_part1] * 1e3, ".", color="green", ms=2, label="attracting (Part I)")
# plt.plot(v_part1[~attract_part1], i_part1[~attract_part1] * 1e3, ".", color="red", ms=2, label="repelling (Part I)")
# plt.plot(v_cycle, im_cycle * 1e3, color="k", lw=1.2, label="limit cycle, I = 20 µA")
# plt.yscale("log")
# plt.xlim(0, 1.2)
# plt.ylim(1e-4, 1e2)
# plt.xlabel("v (V)"); plt.ylabel(r"$i_M$ (mA)")
# plt.grid(alpha=0.3); plt.legend()
# plt.tight_layout()
# plt.savefig(f"q4_cycle_Rp{Rp:.0e}.pdf")
# # plt.show()

# # Durations (these durations is computed thanks to the graph for values used)
# t_c = traj1.t
# x_c = np.clip(traj1.y[1], 0, 1)
# v_c = traj1.y[0]
# t_start = spikes_20[2]
# t_end = spikes_20[3]
# period = t_end - t_start
# one = (t_c >= t_start) & (t_c < t_end)
# t_metal = 0.0
# for i in range(len(t_c) - 1):
#     if one[i] and x_c[i] >= 0.5:
#         t_metal += t_c[i + 1] - t_c[i]
# print(f"Period = {period*1e6:.3f} us.\nMetallic phase (x > 0.5) = {t_metal*1e9:.1f} ns\nInsulating phase (charging) = {(period - t_metal)*1e6:.3f} us\n")
# print(f"v_min = {v_c[one].min():.4f} V, v_max = {v_c[one].max():.4f} V")



# t_one = t_c[one]
# v_one = v_c[one]

# t_on_start = 0.0
# t_on_end = 0.0
# for i in range(len(t_c) - 1):
#     if t_c[i] < t_end and x_c[i] < 0.01 and x_c[i + 1] >= 0.01:
#         t_on_start = t_c[i]
#     if t_c[i] < t_end + 5e-9 and x_c[i] < 0.9 and x_c[i + 1] >= 0.9:
#         t_on_end = t_c[i]


# t_vmin = t_one[np.argmin(v_one)]

# t_off_start = 0.0
# t_off_end = 0.0
# for i in range(len(t_c) - 1):
#     if t_start < t_c[i] < t_start + 1e-6:
#         if x_c[i] >= 0.9 and x_c[i + 1] < 0.9 and t_off_start == 0.0:
#             t_off_start = t_c[i]
#         if x_c[i] >= 0.01 and x_c[i + 1] < 0.01 and t_off_end == 0.0:
#             t_off_end = t_c[i]

# print(f"Switch ON  (x : 0.01 -> 0.9)  : {(t_on_end - t_on_start)*1e9:.2f} ns")
# print(f"Discharge  (spike -> v_min)   : {(t_vmin - t_start)*1e9:.2f} ns")
# print(f"Switch OFF (x : 0.9 -> 0.01)  : {(t_off_end - t_off_start)*1e9:.2f} ns")
# print(f"Charging   (v_min -> next spike) : {(t_end - t_vmin)*1e6:.3f} us")
# print(" ")



# ##########
# ##  Q5  ##
# ##########
# print("Q5:\n")

# I_q5 = np.logspace(np.log10(1e-6), np.log10(3e-3), 5000)
# v_q5 = np.zeros(len(I_q5))
# nature_q5 = []
# for k in range(len(I_q5)):
#     x_k, v_k = get_equilibrium_log(I_q5[k], Rp)
#     v_q5[k] = v_k
#     nature_q5.append(get_nature(get_eigenvalues(get_jacobian(v_k, x_k, Rp))))

# # Nature
# for k in range(len(I_q5) - 1):
#     if nature_q5[k] != nature_q5[k + 1]:
#         print(f"From I = {I_q5[k]*1e6:.3f} uA to {I_q5[k+1]*1e6:.3f} uA : {nature_q5[k]} -> {nature_q5[k+1]}")

# # Hopf
# I_hopf = []
# for k in range(len(I_q5) - 1):
#     if np.sign(trace_jacobian(I_q5[k], Rp)) != np.sign(trace_jacobian(I_q5[k + 1], Rp)):
#         I_hopf.append(brentq(trace_jacobian, I_q5[k], I_q5[k + 1], args=(Rp, ), xtol=1e-16))
# for I_h in I_hopf:
#     x_h, v_h = get_equilibrium_log(I_h, Rp)
#     lam_h = get_eigenvalues(get_jacobian(v_h, x_h, Rp))
#     print(f"Hopf : I = {I_h*1e6:.3f} uA, v = {v_h:.4f} V, eigenvalues = {lam_h}, "
#           f"f = Im/2pi = {abs(lam_h[0].imag)/(2*np.pi)/1e6:.2f} MHz")

# # Eigenvalues for changement of nature no Hopf
# for k in range(len(I_q5) - 1):
#     node_k = "node" in nature_q5[k]
#     node_k1 = "node" in nature_q5[k + 1]
#     if node_k != node_k1:
#         I_nf = brentq(discriminant, I_q5[k], I_q5[k + 1], args=(Rp, ), xtol=1e-18)
#         x_nf, v_nf = get_equilibrium_log(I_nf, Rp)
#         print(f"Node <-> focus : I = {I_nf*1e6:.3f} uA, double eigenvalue = {np.trace(get_jacobian(v_nf, x_nf, Rp))/2:.3e}")

# colors_q5 = {"Attractive node": "darkgreen", "Attractive focus": "limegreen",
#              "Repelling node": "darkred", "Repelling focus": "orange"}
# plt.figure(figsize=(7, 4.5))
# for nat in colors_q5:
#     mask = np.array([n == nat for n in nature_q5])
#     plt.plot(I_q5[mask] * 1e6, v_q5[mask], ".", color=colors_q5[nat], ms=3, label=nat)
# for I_h in I_hopf:
#     plt.axvline(I_h * 1e6, ls=":", color="k", lw=0.8)
# plt.xscale("log")
# plt.xlabel("I (µA)"); plt.ylabel("v (V)")
# plt.grid(alpha=0.3); plt.legend(markerscale=4)
# plt.tight_layout()
# plt.savefig(f"q5_Iv_{Rp:.0e}.pdf")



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


# I_grid = np.logspace(np.log10(2e-6), np.log10(3e-3), 1500)
# Rps = np.logspace(np.log10(10e3), np.log10(10e7), 50)
# res = np.array([get_hopf(I_grid, Rp) for Rp in Rps])
# Ic1, vc1, Ic2, vc2 = res.T

# plt.figure(figsize=(7, 4.5))
# plt.plot(Rps/1e3, Ic1*1e6, "o-", ms=3, label=r"$I_{c,1}$")
# plt.plot(Rps/1e3, Ic2*1e6, "o-", ms=3, label=r"$I_{c,2}$")
# plt.xscale("log"); plt.yscale("log")
# plt.xlabel(r"$R_p$ (kΩ)"); plt.ylabel("I (µA)")
# plt.grid(alpha=0.3); plt.legend()
# plt.tight_layout()
# plt.savefig("Ic_vs_Rp.pdf")
# plt.show()



### PROJECT ###
def make_test_image(n=16):
    """Petit damier + dégradé coloré : chaque pixel a une couleur bien distincte."""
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

    

def plot_img(img, img_back):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(img)
    ax[1].imshow(img_back)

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
    if len(spikes) < 3: return 0
    # return 1 / np.mean(np.diff(spikes[1:]))
    return 1 / np.mean(np.diff(spikes))


Rp = np.inf
I_grid = np.logspace(np.log10(2e-6), np.log10(3e-3), 1500)
Ic1, vc1, Ic2, vc2 = get_hopf(I_grid, Rp)
T_obs = 120e-6

Imin = Ic1 * 1.1
Imax = Ic2 * 0.9

img = make_test_line(n = 3)
I_pixels = intensity_to_current(img, Imin, Imax)
f_pixels = np.zeros_like(img)
print("Image created")


for i in range(img.shape[0]):
    for j in range(img.shape[1]):
        for c in range(3):
            Ip = I_pixels[i, j, c]
            traj = trajectory(Ip, 0.5, 1e-6, Rp,T_obs)
            spikes = get_spikes(traj)
            f_pixels[i, j, c] = compute_spikes_freq(spikes)
            print(i, j, c, f_pixels[i, j, c], Ip)

print("Frequency acquired")

I_back = linear_freq_to_current(f_pixels, vc1, vc2)
print("Freq to current")
img_back = current_to_intensity(I_back, Imin, Imax)
print("Current to intensity")
plot_img(img, img_back)