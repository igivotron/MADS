import numpy as np
from numpy.linalg import eigvals, det
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import fsolve, brentq
from scipy.integrate import solve_ivp

rng = np.random.default_rng(42)

Roff = 122.8e3
MT = 3333
Gamma0Dt = 4.73e-5
C = 1.25e-13
Cp = 100e-12

eps = 1e-12

Is = np.array([5, 10, 600, 1000, 2000]) * 1e-6
xs = np.linspace(eps, 1-eps, 1000)
palette = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
palette10 = [mpl.colors.to_hex(c) for c in plt.cm.viridis(np.linspace(0.05, 0.95, 10))]

def get_x_eq(x, I):
    return I*I*Roff*np.log(1/x) - Gamma0Dt * (1 + (MT-1)*x*x)

def zero_x_eq(I):
    return brentq(get_x_eq, eps, 1-eps, args=(I,))
    # return fsolve(x_eq, x0=np.array([0.5]), args=np.array([I]))[0]

def zeros_x_eq(Is):
    x = np.zeros_like(Is)
    for i in range(len(Is)):
        x[i] = zero_x_eq(Is[i])
    return x

def get_v_eq(x, I):
    k1 = 1 + (MT -1)*x*x
    return (I*Roff) / k1

def get_equilibrium(I):
    x_eq = zero_x_eq(I)
    v_eq = get_v_eq(x_eq, I)
    return x_eq, v_eq

def get_equilibriums(Is):
    x_eq = zeros_x_eq(Is)
    v_eq = np.zeros_like(x_eq)
    for i in range(len(Is)):
        v_eq[i] = get_v_eq(x_eq[i], Is[i])
    return x_eq, v_eq

def system(t, s, I):
    v, x = s
    x = np.clip(x, eps, 1-eps)
    k1 = (1 + (MT-1)*x*x)/Roff
    dv = (I - k1*v)/Cp
    dx = (k1*v*v - Gamma0Dt/np.log(1/x))/C
    return [dv, dx]

def trajectory(I, v0, x0, T=40e-6):
    sol = solve_ivp(system, [0, T], [v0, x0], args=(I,), method="Radau", rtol=1e-8, atol=1e-12, dense_output=True, max_step=1e-9)
    return sol


def random_ics(I, n=10, xmin=1e-9, xmax=0.9, vmin=0.0, vmax=1.2):
    x0 = 10**rng.uniform(np.log10(xmin), np.log10(xmax), n)
    v0 = rng.uniform(vmin, vmax, n)
    return v0, x0

def plot_random_trajectories(I, colors, n=10, T=40e-6):
    xs_, vs_ = get_equilibrium(I)
    v0s, x0s = random_ics(I, n)
    plt.figure()
    i = 0
    for v0, x0 in zip(v0s, x0s):
        sol = trajectory(I, v0, x0, T)
        plt.plot(sol.y[1], sol.y[0], color=colors[i], lw=1, alpha=0.7)
        plt.plot(x0, v0, ".", color=colors[i])
        i+=1
    plt.plot(xs_, vs_, "ko")
    plt.xscale("log")
    plt.xlabel("x"); plt.ylabel("v (V)")
    plt.title(f"I = {I*1e6:.0f} µA")
    plt.show()


def print_eq(x_eq, v_eq):
    print("Equilibrium (x e6, v")
    for i in range(len(x_eq)):
        print(f"({x_eq[i]*1e6:.6f}, {v_eq[i]:.6f})")
    print(" ")

def get_jacobian(v, x):
    df1dx = -2 * (MT-1)*x*v/(Cp * Roff)
    df1dv = -(1+(MT-1)*x*x) / (Cp * Roff)
    df2dx = (2*(MT-1)*x*v*v/Roff - Gamma0Dt/(x * np.log(1/x)**2))/C
    df2dv = 2*v * (1+(MT-1)*x*x) / (C*Roff)
    J = np.zeros((2, 2))
    J[0, 0] = df1dv
    J[0, 1] = df1dx
    J[1, 0] = df2dv
    J[1, 1] = df2dx
    return J

def linearized(x, v, x_eq, v_eq, J):
    x_tild = x - x_eq
    v_tild = v - v_eq
    X = np.array([v_tild, x_tild])
    return J@X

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



def plot_x_eq(Is):
    plt.figure()
    i=0
    for I in Is:
        g = get_x_eq(xs, I)
        zero = zero_x_eq(I)
        plt.plot(xs, g, label=f"I = {I*1e6:.2f}uA; zero = {zero:.6f}", color=palette[i])
        plt.axvline(zero, linestyle=':', color=palette[i])
        i+=1

    plt.xlabel("x")
    plt.ylabel("g(x)")
    plt.title("Zeros for x equilibrium")
    plt.axhline(0, color='red', linestyle=':')
    plt.legend()
    plt.xlim(0, 1)
    plt.ylim(-0.1, 0.1)
    plt.show()


styles = {
    "Attractive node":  dict(marker="o", filled=True),
    "Attractive focus": dict(marker="^", filled=True),
    "Repelling node":   dict(marker="o", filled=False),
    "Repelling focus":  dict(marker="^", filled=False),
    "Saddle":           dict(marker="s", filled=False),
    "Center":           dict(marker="D", filled=False),
}

def plot_trajectories(trajs, Is, colors, ncols=3):
    n = len(Is)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows), squeeze=False)
    axes = axes.ravel()

    for ax, I, c in zip(axes, Is, colors):
        for sol in trajs[I]:
            ax.plot(sol.y[1], sol.y[0], color=c, lw=1, alpha=0.7)
            ax.plot(sol.y[1][0], sol.y[0][0], ".", color=c)

        x_s, v_s = get_equilibrium(I)
        _, _, nature = stability(get_jacobian(v_s, x_s), rtol=1e-12)
        st = styles.get(nature, dict(marker="x", filled=True))
        ax.scatter(x_s, v_s, s=80, zorder=3, marker=st["marker"],
                   facecolors=c if st["filled"] else "none",
                   edgecolors="k", label=nature)

        ax.set_xscale("log")
        ax.set_xlabel("x"); ax.set_ylabel("v (V)")
        ax.set_title(f"I = {I*1e6:.0f} µA")
        ax.legend(loc="best")
        # ax.grid()

    for ax in axes[n:]: ax.axis("off")
    fig.tight_layout()
    plt.show()
    

def comput_Im(v, x):
    return (1 + (MT-1)*x*x)/ Roff * v

def get_im(traj):
    v = traj.y[0]
    x = traj.y[1]
    n = len(x)
    im = np.zeros_like(v)
    for i in range(n): im[i] = comput_Im(v[i], x[i])
    return im

def plot_im(trajs, Is, colors, ncols=3):
    n = len(Is)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows), squeeze=False)
    axes = axes.ravel()

    for ax, I, c in zip(axes, Is, colors):
        for sol in trajs[I]:
            im = get_im(sol)
            ax.plot(sol.y[0], im, color=c, lw=1, alpha=0.7)
            ax.plot(sol.y[0][0], im[0], ".", color=c)

        ax.set_xscale("log")
        ax.set_xlabel("v (V)"); ax.set_ylabel(r"$i_M$ (A)")
        ax.set_title(f"I = {I*1e6:.0f} µA")
        ax.legend(loc="best")
    for ax in axes[n:]: ax.axis("off")
    fig.tight_layout()
    plt.show()

def vh(x):
    return np.sqrt(Roff / (1 + (MT-1)*x*x) * Gamma0Dt / np.log(1/x))

################################ Functions Claude ###########################################

def get_x_eq_log(u, I):
    # Same equation as get_x_eq, written with u = ln(x).
    # Needed for small currents (Q5, Q6) : at I = 1 uA, x_eq ~ exp(-385) is below eps
    return -I*I*Roff*u - Gamma0Dt * (1 + (MT-1)*np.exp(2*u))

def get_equilibrium_log(I):
    u = brentq(get_x_eq_log, -1e5, -1e-15, args=(I,), xtol=1e-14)
    x_eq = np.exp(u)
    v_eq = get_v_eq(x_eq, I)
    return x_eq, v_eq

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

def trace_jacobian(I):
    x_k, v_k = get_equilibrium_log(I)
    return np.trace(get_jacobian(v_k, x_k))


#################################  End functions Claude  ###########################################

def get_spikes(sol):
    t = sol.t
    x = sol.y[1]
    spikes = []
    for i in range(len(x) - 1):
        # 0.5 is taken arbitrarily (and we can see in graphs) + 0.5 is more metallic than insulating
        if x[i] < 0.5 and x[i + 1] >= 0.5:
            spikes.append(t[i])
    return np.array(spikes)

def discriminant(I):
    x_k, v_k = get_equilibrium_log(I)
    J_k = get_jacobian(v_k, x_k)
    return (np.trace(J_k) / 2)**2 / det(J_k) - 1

##########
##  Q2  ##
##########

print("Q2:\n")
print("a:\n")

plot_x_eq(Is)
x_eq, v_eq = get_equilibriums(Is)
print_eq(x_eq, v_eq)


T_q2 = [40e-6, 40e-6, 2e-6, 2e-6, 2e-6]
trajs_q2 = {}
for i in range(len(Is)):
    I = Is[i]
    v0s, x0s = random_ics(I, n=4)
    trajs_q2[I] = []
    for k in range(len(v0s)):
        sol = trajectory(I, v0s[k], x0s[k], T=T_q2[i])
        # For x is between [1, eps]
        sol.y[1] = np.clip(sol.y[1], eps, 1)
        trajs_q2[I].append(sol)
plot_trajectories(trajs_q2, Is, palette, ncols=3)



print("b:\n")

J_5 = get_jacobian(v_eq[0], x_eq[0])
print(J_5)


print("c:\n")

for i in range(len(Is)):
    print(f"I = {Is[i]*1e6:.0f} uA\n")
    stability(get_jacobian(v_eq[i], x_eq[i]))


##########
##  Q3  ##
##########
print("Q3:\n")

I0 = 5e-6
I1 = 20e-6
v0 = 0.5
x0 = 1e-6

traj0 = trajectory(I0, v0, x0, T=60e-6)
traj1 = trajectory(I1, v0, x0, T=60e-6)

# For x is between [1, eps] (The same tehod like Q2)
x_traj0 = np.clip(traj0.y[1], eps, 1)
x_traj1 = np.clip(traj1.y[1], eps, 1)


plt.figure(figsize=(7, 4.5))
plt.plot(x_traj1, traj1.y[0], color=palette[3], lw=1, label=f"I = {I1*1e6:.0f} µA")
plt.plot(x_traj0, traj0.y[0], color=palette[0], lw=1, linestyle="--", label=f"I = {I0*1e6:.0f} µA")
plt.plot(x0, v0, "k.", ms=8, label="initial condition")
plt.xscale("log")
plt.xlabel("x"); plt.ylabel("v (V)")
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig("q3_plane.pdf")
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(traj1.t * 1e6, traj1.y[0], color=palette[3], label=f"I = {I1*1e6:.0f} µA")
axes[0].plot(traj0.t * 1e6, traj0.y[0], color=palette[0], linestyle="--", label=f"I = {I0*1e6:.0f} µA")
axes[1].plot(traj1.t * 1e6, x_traj1, color=palette[3], label=f"I = {I1*1e6:.0f} µA")
axes[1].plot(traj0.t * 1e6, x_traj0, color=palette[0], linestyle="--", label=f"I = {I0*1e6:.0f} µA")
axes[0].set(xlabel="t (µs)", ylabel="v (V)")
axes[1].set(xlabel="t (µs)", ylabel="x", yscale="log")
for ax in axes:
    ax.grid(alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig("q3_time.pdf")
plt.show()


##########
##  Q4  ##
##########
print("Q4:\n")

spikes_20 = get_spikes(traj1)
cycle = traj1.t > spikes_20[1]
v_cycle = traj1.y[0][cycle]
x_cycle = np.clip(traj1.y[1][cycle], eps, 1)
im_cycle = comput_Im(v_cycle, x_cycle)


x_grid = np.logspace(-300, np.log10(1 - 1e-9), 20000)
v_part1 = vh(x_grid)
i_part1 = comput_Im(v_part1, x_grid)
# attracting if vh is increasing in x, repelling otherwise
attract_part1 = np.zeros(len(x_grid), dtype=bool)
for k in range(len(x_grid) - 1):
    attract_part1[k] = v_part1[k + 1] > v_part1[k]

plt.figure(figsize=(7, 4.5))
plt.plot(v_part1[attract_part1], i_part1[attract_part1] * 1e3, ".", color="green", ms=2, label="attracting (Part I)")
plt.plot(v_part1[~attract_part1], i_part1[~attract_part1] * 1e3, ".", color="red", ms=2, label="repelling (Part I)")
plt.plot(v_cycle, im_cycle * 1e3, color="k", lw=1.2, label="limit cycle, I = 20 µA")
plt.yscale("log")
plt.xlim(0, 1.2)
plt.ylim(1e-4, 1e2)
plt.xlabel("v (V)"); plt.ylabel(r"$i_M$ (mA)")
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig("q4_cycle.pdf")
plt.show()

# Durations (these durations is computed thanks to the graph for values used)
t_c = traj1.t
x_c = np.clip(traj1.y[1], 0, 1)
v_c = traj1.y[0]
t_start = spikes_20[2]
t_end = spikes_20[3]
period = t_end - t_start
one = (t_c >= t_start) & (t_c < t_end)
t_metal = 0.0
for i in range(len(t_c) - 1):
    if one[i] and x_c[i] >= 0.5:
        t_metal += t_c[i + 1] - t_c[i]
print(f"Period = {period*1e6:.3f} us.\nMetallic phase (x > 0.5) = {t_metal*1e9:.1f} ns\nInsulating phase (charging) = {(period - t_metal)*1e6:.3f} us\n")
print(f"v_min = {v_c[one].min():.4f} V, v_max = {v_c[one].max():.4f} V")



t_one = t_c[one]
v_one = v_c[one]

t_on_start = 0.0
t_on_end = 0.0
for i in range(len(t_c) - 1):
    if t_c[i] < t_end and x_c[i] < 0.01 and x_c[i + 1] >= 0.01:
        t_on_start = t_c[i]
    if t_c[i] < t_end + 5e-9 and x_c[i] < 0.9 and x_c[i + 1] >= 0.9:
        t_on_end = t_c[i]


t_vmin = t_one[np.argmin(v_one)]

t_off_start = 0.0
t_off_end = 0.0
for i in range(len(t_c) - 1):
    if t_start < t_c[i] < t_start + 1e-6:
        if x_c[i] >= 0.9 and x_c[i + 1] < 0.9 and t_off_start == 0.0:
            t_off_start = t_c[i]
        if x_c[i] >= 0.01 and x_c[i + 1] < 0.01 and t_off_end == 0.0:
            t_off_end = t_c[i]

print(f"Switch ON  (x : 0.01 -> 0.9)  : {(t_on_end - t_on_start)*1e9:.2f} ns")
print(f"Discharge  (spike -> v_min)   : {(t_vmin - t_start)*1e9:.2f} ns")
print(f"Switch OFF (x : 0.9 -> 0.01)  : {(t_off_end - t_off_start)*1e9:.2f} ns")
print(f"Charging   (v_min -> next spike) : {(t_end - t_vmin)*1e6:.3f} us")
print(" ")

##########
##  Q5  ##
##########
print("Q5:\n")

I_q5 = np.logspace(np.log10(1e-6), np.log10(3e-3), 5000)
v_q5 = np.zeros(len(I_q5))
nature_q5 = []
for k in range(len(I_q5)):
    x_k, v_k = get_equilibrium_log(I_q5[k])
    v_q5[k] = v_k
    nature_q5.append(get_nature(get_eigenvalues(get_jacobian(v_k, x_k))))

# Nature
for k in range(len(I_q5) - 1):
    if nature_q5[k] != nature_q5[k + 1]:
        print(f"Between I = {I_q5[k]*1e6:.3f} uA and {I_q5[k+1]*1e6:.3f} uA : {nature_q5[k]} -> {nature_q5[k+1]}")

# Hopf
I_hopf = []
for k in range(len(I_q5) - 1):
    if np.sign(trace_jacobian(I_q5[k])) != np.sign(trace_jacobian(I_q5[k + 1])):
        I_hopf.append(brentq(trace_jacobian, I_q5[k], I_q5[k + 1], xtol=1e-16))
for I_h in I_hopf:
    x_h, v_h = get_equilibrium_log(I_h)
    lam_h = get_eigenvalues(get_jacobian(v_h, x_h))
    print(f"Hopf : I = {I_h*1e6:.3f} uA, v = {v_h:.4f} V, eigenvalues = {lam_h}, "
          f"f = Im/2pi = {abs(lam_h[0].imag)/(2*np.pi)/1e6:.2f} MHz")

# Eigenvalues for changement of nature no Hopf
for k in range(len(I_q5) - 1):
    node_k = "node" in nature_q5[k]
    node_k1 = "node" in nature_q5[k + 1]
    if node_k != node_k1:
        I_nf = brentq(discriminant, I_q5[k], I_q5[k + 1], xtol=1e-18)
        x_nf, v_nf = get_equilibrium_log(I_nf)
        print(f"Node <-> focus : I = {I_nf*1e6:.3f} uA, double eigenvalue = {np.trace(get_jacobian(v_nf, x_nf))/2:.3e}")

colors_q5 = {"Attractive node": "darkgreen", "Attractive focus": "limegreen",
             "Repelling node": "darkred", "Repelling focus": "orange"}
plt.figure(figsize=(7, 4.5))
for nat in colors_q5:
    mask = np.array([n == nat for n in nature_q5])
    plt.plot(I_q5[mask] * 1e6, v_q5[mask], ".", color=colors_q5[nat], ms=3, label=nat)
for I_h in I_hopf:
    plt.axvline(I_h * 1e6, ls=":", color="k", lw=0.8)
plt.xscale("log")
plt.xlabel("I (µA)"); plt.ylabel("v (V)")
plt.grid(alpha=0.3); plt.legend(markerscale=4)
plt.tight_layout()
plt.savefig("q5_Iv.pdf")
plt.show()


##########
##  Q6  ##
##########
print("Q6:\n")

# Compute trJ without Cp
I_q6 = np.logspace(-6, -2, 4000)
a_q6 = np.zeros(len(I_q6))
b_q6 = np.zeros(len(I_q6))
for k in range(len(I_q6)):
    x_k, v_k = get_equilibrium_log(I_q6[k])
    J_k = get_jacobian(v_k, x_k)
    a_q6[k] = J_k[1, 1]
    b_q6[k] = -J_k[0, 0] * Cp

# We add Cp
Cps = np.logspace(-15, -8, 300)
Cp_crit = []
I_crit_1 = []
I_crit_2 = []
for Cp_k in Cps:
    trace = a_q6 - b_q6 / Cp_k
    crossings = []
    for k in range(len(I_q6) - 1):
        if np.sign(trace[k]) != np.sign(trace[k + 1]):
            crossings.append(I_q6[k])
    if len(crossings) == 2:
        Cp_crit.append(Cp_k)
        I_crit_1.append(crossings[0])
        I_crit_2.append(crossings[1])

# Find capcitance min --> no oscillation
Cp_min = np.inf
for k in range(len(I_q6)):
    if a_q6[k] > 0 and b_q6[k] / a_q6[k] < Cp_min:
        Cp_min = b_q6[k] / a_q6[k]
        I_at_Cp_min = I_q6[k]
print(f"Cp_min = {Cp_min*1e15:.2f} fF | I = {I_at_Cp_min*1e6:.2f} uA")

# Critical currents for a few capacitances
for Cp_k in [1e-14, 1e-13, 1e-12, 1e-10]:
    trace = a_q6 - b_q6 / Cp_k
    crossings = []
    for k in range(len(I_q6) - 1):
        if np.sign(trace[k]) != np.sign(trace[k + 1]):
            crossings.append(I_q6[k])
    print(f"Cp = {Cp_k*1e12:g} pF --> critical currents = {np.round(np.array(crossings)*1e6, 2)} uA")

# Verification of oscilation near to the Hopf bifurcation
Cp_save = Cp
for Cp in [3e-15, 5e-15]:
    sol = trajectory(12.4e-6, 0.5, 1e-6, T=1.5e-6)
    late = sol.t > 0.75e-6
    x_late = np.clip(sol.y[1][late], 0, 1)
    v_late = sol.y[0][late]
    print(f"Cp = {Cp*1e15:.0f} fF, I = 12.4 uA : v between {v_late.min():.3f} and {v_late.max():.3f} V, x between {x_late.min():.4f} and {x_late.max():.4f}")
Cp = Cp_save

plt.figure(figsize=(7, 4.5))
plt.plot(np.array(Cp_crit) * 1e12, np.array(I_crit_1) * 1e6, color=palette[0], label=r"$I_{c,1}$")
plt.plot(np.array(Cp_crit) * 1e12, np.array(I_crit_2) * 1e6, color=palette[3], label=r"$I_{c,2}$")
plt.axvline(Cp_min * 1e12, ls=":", color="k", lw=0.8, label=r"$C_{p,min}$")
# Below Cp_min there is no critical current : no spike for any I
plt.axvspan(1e-3, Cp_min * 1e12, color="grey", alpha=0.2, label="no spike")
plt.xscale("log"); plt.yscale("log")
plt.xlim(1e-3, 1e4)      # 1 fF to 10 nF
plt.xlabel(r"$C_p$ (pF)"); plt.ylabel("I (µA)")
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig("q6_Cp.pdf")
plt.show()


##########
##  Q7  ##
##########
print("Q7:\n")

I_q7 = np.array([10, 15, 20, 50, 100, 200, 500, 600, 700, 800, 900]) * 1e-6
trajs_q7 = []
f_sim = np.zeros(len(I_q7))
f_lin = np.zeros(len(I_q7))
for k in range(len(I_q7)):
    sol = trajectory(I_q7[k], 0.5, 1e-6, T=40e-6)
    trajs_q7.append(sol)

    # Frequency from the simulation (first spike ignored)
    spikes = get_spikes(sol)
    if len(spikes) >= 3:
        f_sim[k] = 1 / np.mean(np.diff(spikes[1:]))
    else:
        f_sim[k] = 1 / (spikes[1] - spikes[0]) # For the case with only 2 spikes

    # Frequency suggested by the imaginary part of the eigenvalues
    x_k, v_k = get_equilibrium(I_q7[k])
    lam = get_eigenvalues(get_jacobian(v_k, x_k))
    f_lin[k] = abs(lam[0].imag) / (2*np.pi)

    print(f"I = {I_q7[k]*1e6:.0f} uA : {len(spikes)} spikes, f_sim = {f_sim[k]/1e6:.4f} MHz, f_lin = {f_lin[k]/1e6:.4f} MHz, eigenvalues = {lam}")

# Frequency from the eigenvalues for bifurcation more smooth
I_near = 925e-6
sol_near = trajectory(I_near, 0.5, 1e-6, T=0.5e-6)
t_n = sol_near.t[sol_near.t > 0.25e-6]
v_n = sol_near.y[0][sol_near.t > 0.25e-6]
v_mean = np.mean(v_n)
ups = []
for i in range(len(v_n) - 1):
    if v_n[i] < v_mean and v_n[i + 1] >= v_mean:
        ups.append(t_n[i])
f_near = 1 / np.mean(np.diff(ups))

x_k, v_k = get_equilibrium(I_near)
lam_near = get_eigenvalues(get_jacobian(v_k, x_k))
print(f"I = {I_near*1e6:.0f} uA : f_sim = {f_near/1e6:.1f} MHz, Im/2pi = {abs(lam_near[0].imag)/(2*np.pi)/1e6:.1f} MHz")


plt.figure(figsize=(8, 4))
for k, c in [(0, palette[0]), (2, palette[1]), (3, palette[3])]:
    plt.plot(trajs_q7[k].t * 1e6, trajs_q7[k].y[0], color=c, lw=1, label=f"I = {I_q7[k]*1e6:.0f} µA")
plt.xlabel("t (µs)"); plt.ylabel("v (V)")
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig("q7a_v.pdf")
plt.show()

# Approximation
v_on = 1.007
v_off = 0.08
I_approx = np.logspace(-5, np.log10(5e-4), 100)
f_approx = I_approx / (Cp * (v_on - v_off))
for k in range(len(I_q7)):
    f_a = I_q7[k] / (Cp * (v_on - v_off))
    print(f"I = {I_q7[k]*1e6:.0f} uA : f_approx = {f_a/1e6:.4f} MHz, error = {(f_a - f_sim[k])/f_sim[k]*100:.1f} %")


plt.figure(figsize=(7, 4.5))
plt.plot(I_q7 * 1e6, f_sim / 1e6, "o", color=palette[0], label="simulation")
plt.plot(I_approx * 1e6, f_approx / 1e6, "--", color=palette[3], label=r"$I / (C_p (v_{on} - v_{off}))$")
plt.xscale("log"); plt.yscale("log")
plt.xlabel("I (µA)"); plt.ylabel("f (MHz)")
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig("q7_freq.pdf")
plt.show()