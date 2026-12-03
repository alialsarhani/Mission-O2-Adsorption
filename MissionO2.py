import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


# STAGE 1: Isotherm data (Table 1, 303 K) and parameter estimation
# Fitting: nonlinear least squares (scipy curve_fit, Levenberg-Marquardt).

import os
import openpyxl

ISOTHERM_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Isotherm.xlsx")


def read_isotherms(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    out = {}
    for ws in wb.worksheets:
        name = ws.title.replace("_x0009_", "").strip()   # sheet names carry a tab
        blocks, gas = {}, None
        for row in ws.iter_rows(values_only=True):
            first, second = row[0], row[1] if len(row) > 1 else None
            if isinstance(first, str) and first.strip() in ("N2", "O2"):
                gas = first.strip()
                blocks[gas] = []
            elif gas and isinstance(first, (int, float)) and isinstance(second, (int, float)):
                blocks[gas].append((first, second))
        out[name] = {g: np.array(v, dtype=float) for g, v in blocks.items()}
    return out


data = read_isotherms(ISOTHERM_FILE)


def langmuir(P, qs, K):
    return qs * K * P / (1 + K * P)


def r_squared(y, y_fit):
    return 1 - np.sum((y - y_fit)**2) / np.sum((y - np.mean(y))**2)


def fit_isotherms(d):
    P_N2, q_N2 = d["N2"][:, 0], d["N2"][:, 1]
    P_O2, q_O2 = d["O2"][:, 0], d["O2"][:, 1]

    # Step 1: N2 -> qs, K_N2  (K scaled by 1e-6 so both parameters are order 1)
    (qs, kN), _ = curve_fit(lambda P, qs, k: langmuir(P, qs, k * 1e-6),
                                 P_N2, q_N2, p0=[2.0, 1.0])
    K_N2 = kN * 1e-6

    # Step 2: O2 -> K_O2 with qs fixed
    (kO,), _ = curve_fit(lambda P, k: langmuir(P, qs, k * 1e-6),
                              P_O2, q_O2, p0=[0.5])
    K_O2 = kO * 1e-6

    R2 = {"N2": r_squared(q_N2, langmuir(P_N2, qs, K_N2)),
          "O2": r_squared(q_O2, langmuir(P_O2, qs, K_O2))}
    return qs, K_N2, K_O2, R2


fits = {name: fit_isotherms(d) for name, d in data.items()}

def rmse(y, y_fit):
    return np.sqrt(np.mean((y - y_fit)**2))


def sips(P, qs, b, m):
    return qs * (b * P)**m / (1 + (b * P)**m)


def fit_sips(P, q, p0_qs, p0_b):
    p, _ = curve_fit(lambda P, qs, b, m: sips(P, qs, b * 1e-6, m), P, q,
                     p0=[p0_qs, p0_b * 1e6, 1.0],
                     bounds=([0, 0, 0.2], [50, 100, 3]), maxfev=20000)
    return p[0], p[1] * 1e-6, p[2]


sips_fits = {}          # (material, gas) -> (qs, b, m)
fit_stats = {}          # (material, gas) -> (R2_Langmuir, RMSE_Langmuir, R2_Sips, RMSE_Sips)
for name, d in data.items():
    qs_f, KN_f, KO_f = fits[name][:3]
    for gas, K_f in [("N2", KN_f), ("O2", KO_f)]:
        P, q = d[gas][:, 0], d[gas][:, 1]
        sips_fits[(name, gas)] = fit_sips(P, q, qs_f, K_f)
        qL = langmuir(P, qs_f, K_f)
        qS = sips(P, *sips_fits[(name, gas)])
        fit_stats[(name, gas)] = (r_squared(q, qL), rmse(q, qL), r_squared(q, qS), rmse(q, qS))

# Romulus
qs_rom, K_N2_rom, K_O2_rom = fits["Romulus"][:3]

# Remus
qs_rem, K_N2_rem, K_O2_rem = fits["Remus"][:3]



#  Column dimensions
L     = 0.32       # column length [m]
eps   = 0.32       # bed void fraction
rho_s = 990.0      # particle density [kg/m3]
r_p   = 0.001      # particle radius [m]

#  Properties and constants
tau = 3.0          # tortuosity
D_m = 7.481e-5     # molecular diffusivity [m2/s]
R   = 8.314        # gas constant [m3 Pa/(mol K)]

#  Operating conditions
T    = 303.0       # temperature [K]
P    = 100e3       # total pressure [Pa]
u_in = 4.864e-3    # inlet superficial velocity [m/s]

#parameters :
v   = u_in / eps  # interstitial velocity
D_L = 0.7 * D_m + v * r_p
D_p = D_m / tau
k   = 15 * D_p / r_p**2  # LDF constant
F   = (R * T / P) * rho_s * (1 - eps) / eps   # sink term factor in Eq. 1 [kg/mol]
# STAGE 3: Material choice, extended Langmuir, grid, initial state:

material = "Romulus"        # chosen material; used in the sensitivity study

if material == "Romulus":
    qs, K_N2, K_O2 = qs_rom, K_N2_rom, K_O2_rom
else:
    qs, K_N2, K_O2 = qs_rem, K_N2_rem, K_O2_rem

def q_star_N2(y):
    return qs * K_N2 * P * y / (1 + K_N2 * P * y + K_O2 * P * (1 - y))

#  Grid (Method of Lines):

N  = 400
dz = L / (N - 1)
z  = np.linspace(0, L, N)

#Initial state:
y_init = np.zeros(N)  # N2 mole fraction in gas, y_N2(z, 0) = 0
q_init = np.zeros(N)  # N2 loading on solid,   q_N2(z, 0) = 0


# STAGE 4: Boundary conditions and right-hand side (the model):

y_feed = 1.0

# Boundary conditions:
def full_y(y_int):

    # Inlet:
    a  = D_L / (v * dz)
    y0 = (y_feed + a * y_int[0]) / (1 + a)

    # Outlet:
    yN = y_int[-1]

    return np.concatenate(([y0], y_int, [yN]))

# Right-hand side: dx/dt
def rhs(t, x):
    y_int = x[:N - 2]          # interior gas mole fractions
    q     = x[N - 2:]          # solid loadings at all nodes
    y     = full_y(y_int)      # full profile, j = 0 ... N-1

    # 1) Solid first (LDF), at every node:  dq/dt = k (q* - q)
    dqdt = k * (q_star_N2(y) - q)

     # 2) Gas, interior nodes j = 1 ... N-2
    j = np.arange(1, N - 1)
    dispersion = D_L * (y[j + 1] - 2 * y[j] + y[j - 1]) / dz**2
    convection = v * (y[j] - y[j - 1]) / dz
    dydt = dispersion - convection - F * dqdt[j]

    return np.concatenate((dydt, dqdt))

x0 = np.concatenate((y_init[1:N - 1], q_init))  #Initial state vector for the solver

t_end  = 2000                              # simulation time [s]
t_eval = np.linspace(0, t_end, 2001)       # times to save results (every 1 s)

sol = solve_ivp(rhs, (0, t_end), x0, method="BDF", t_eval=t_eval, rtol=1e-6, atol=1e-9)

# ---- Unpack the results ----
t = sol.t                                       # times [s]
y_profiles = np.array([full_y(sol.y[:N - 2, i]) for i in range(len(t))])
q_profiles = sol.y[N - 2:].T                    # rows = times, columns = nodes
y_out = y_profiles[:, -1]                       # outlet N2 fraction vs time

def equilibrium_time():
    dq = q_star_N2(1.0) - 0.0
    w  = v / (1 + F * dq)
    return L / w

t_ET = equilibrium_time()


# STAGE 6: Sensitivity study (feed velocity and column length)

L_base, u_base = L, u_in                       # remember Table 2 values

velocity_factors = [0.5, 1, 2, 4]              # multiples of u_in
lengths          = [0.16, 0.32, 0.48, 0.64]    # column lengths [m]


def run_case():
    # run time scales with equilibrium theory, so slow/long cases aren't cut off
    t_ET_case = equilibrium_time()
    t_end_case = 2.5 * t_ET_case
    sol_case = solve_ivp(rhs, (0, t_end_case), x0, method="BDF",
                         t_eval=np.linspace(0, t_end_case, 2001), rtol=1e-6, atol=1e-9)
    y_out_case = np.array([full_y(sol_case.y[:N - 2, i])[-1] for i in range(len(sol_case.t))])
    return sol_case.t, y_out_case, t_ET_case


# ---- 6a. Feed velocity (L = 0.32 m) ----
results_u = {}                                  # u_in -> (t, y_out, t_ET)
for f in velocity_factors:
    L    = L_base
    u_in = f * u_base
    v    = u_in / eps
    D_L  = 0.7 * D_m + v * r_p                  # D_L changes with v (Eq. 2)
    dz   = L / (N - 1)
    results_u[u_in] = run_case()

# ---- 6b. Column length (u_in from Table 2) ----
results_L = {}                                  # L -> (t, y_out, t_ET)
for L_new in lengths:
    L    = L_new
    u_in = u_base
    v    = u_in / eps
    D_L  = 0.7 * D_m + v * r_p
    dz   = L / (N - 1)                          # dz changes with L (N fixed)
    results_L[L] = run_case()

# ---- Put Table 2 values back ----
L, u_in = L_base, u_base
v   = u_in / eps
D_L = 0.7 * D_m + v * r_p
dz  = L / (N - 1)

# (Sensitivity plots are panels (c) and (d) of the combined figure in Stage 11)


# STAGE 7: Base case results, Romulus vs Remus + equilibrium theory check

y_limit = 1e-4                   # breakthrough: first appearance of N2 at the outlet


def breakthrough_time(t, y_out):
    i = np.argmax(y_out >= y_limit)               # first saved point at/above the limit
    return t[i - 1] + (y_limit - y_out[i - 1]) * (t[i] - t[i - 1]) / (y_out[i] - y_out[i - 1])


params   = {"Romulus": (qs_rom, K_N2_rom, K_O2_rom),
            "Remus":   (qs_rem, K_N2_rem, K_O2_rem)}
selected = (qs, K_N2, K_O2)                       # remember the Stage 3 choice
results_base = {}                                 # material -> (t, y_out, t_ET)

for name, (qs, K_N2, K_O2) in params.items():
    results_base[name] = run_case()

qs, K_N2, K_O2 = selected                         # put the Stage 3 choice back


# STAGE 8: Describing the breakthrough curves (base case)


def time_at(t, y_out, level):
    i = np.argmax(y_out >= level)                 # first saved point at/above level
    return t[i - 1] + (level - y_out[i - 1]) * (t[i] - t[i - 1]) / (y_out[i] - y_out[i - 1])




# STAGE 9: Optimal design for Romulus (Q = 5 L/min, L = 0.45 m, m_ads = 3.78 kg)

Q_prod = 8.33e-5                 # product flow, 5 L/min [m3/s]
L_opt  = 0.45                    # column length [m]
m_ads  = 3.78                    # adsorbent mass per column [kg]

A_opt  = m_ads / (rho_s * (1 - eps) * L_opt)      # column area [m2]
u_opt  = Q_prod / A_opt                           # superficial velocity [m/s]
D_opt  = np.sqrt(4 * A_opt / np.pi)               # column diameter [m]

# ---- Run Romulus at the optimal design ----
L_base, u_base = L, u_in                          # remember Table 2 values
qs, K_N2, K_O2 = params["Romulus"]
L    = L_opt
u_in = u_opt
v    = u_in / eps
D_L  = 0.7 * D_m + v * r_p                        # D_L changes with v (Eq. 2)
dz   = L / (N - 1)
t_opt, y_opt, t_ET_opt = run_case()

# put Table 2 values and the Stage 3 material back
L, u_in = L_base, u_base
v   = u_in / eps
D_L = 0.7 * D_m + v * r_p
dz  = L / (N - 1)
qs, K_N2, K_O2 = selected


# =====================================================================
# STAGE 10: Print all results
# =====================================================================

# ---- Isotherm fits ----
print("Isotherm fits at 303 K: Langmuir (shared qs, used in the model) vs Sips")
print("  material gas   Langmuir R2  RMSE     Sips R2   RMSE     Sips qs   Sips m")
for (name, gas), (R2_L, RMSE_L, R2_S, RMSE_S) in fit_stats.items():
    qs_S, b_S, m_S = sips_fits[(name, gas)]
    print(f"  {name:8s} {gas}    {R2_L:.4f}    {RMSE_L:.4f}   {R2_S:.4f}   {RMSE_S:.4f}   "
          f"{qs_S:7.2f}   {m_S:.3f}")

print("\nLangmuir parameters")
print("  material   qs [mol/kg]   K_N2 [1/Pa]   K_O2 [1/Pa]   alpha_N2/O2")
for name, (qs_f, KN_f, KO_f, R2) in fits.items():
    # selectivity: ratio of Langmuir K values (same qs, so = Henry constant ratio)
    print(f"  {name:8s}   {qs_f:9.3f}     {KN_f:.3e}     {KO_f:.3e}     {KN_f / KO_f:6.2f}")

# ---- Base case: breakthrough and equilibrium theory check (Stage 7) ----
print(f"\nBase case (Table 2), breakthrough at outlet y_N2 = {y_limit:g}")
print("  material   q*_N2(y=1)   t_b [s]   t_s [s]   t_ET [s]   t_s/t_ET")
for name, (t_c, y_c, t_ET_c) in results_base.items():
    qs, K_N2, K_O2 = params[name]                 # this material's isotherm
    t_b_c = breakthrough_time(t_c, y_c)
    t_s_c = np.trapezoid(1 - y_c, t_c)
    print(f"  {name:8s}   {q_star_N2(1.0):8.4f}   {t_b_c:7.0f}   {t_s_c:7.0f}   "
          f"{t_ET_c:8.0f}   {t_s_c / t_ET_c:8.4f}")

# ---- Base case: fraction of bed used (Stage 8) ----
print("\nBase case: fraction of bed used")
print("  material   q*_N2   K_N2*P   t_b[s]  t_s[s]   f[-]   L_LES[cm]  L_LUB[cm]")
for name, (t_c, y_c, t_ET_c) in results_base.items():
    qs, K_N2, K_O2 = params[name]                 # this material's isotherm
    t_b_c  = time_at(t_c, y_c, y_limit)
    t_s_c  = np.trapezoid(1 - y_c, t_c)
    f_used = t_b_c / t_s_c                        # fraction of bed used
    L_LES  = f_used * L                           # length of equilibrium section [m]
    L_LUB  = L - L_LES                            # length of unused bed [m]
    print(f"  {name:8s}  {q_star_N2(1.0):6.3f}   {K_N2 * P:6.3f}   {t_b_c:6.0f}  {t_s_c:6.0f}"
          f"   {f_used:5.2f}   {L_LES * 100:8.1f}   {L_LUB * 100:8.1f}")
qs, K_N2, K_O2 = selected                         # put the Stage 3 choice back

# ---- Optimal design (Stage 9) ----
print(f"\nOptimal design: L = {L_opt} m, u_in = {u_opt * 1e3:.2f} mm/s, "
      f"D = {D_opt * 100:.1f} cm, A = {A_opt:.5f} m2, L/D = {L_opt / D_opt:.1f}")
print("  Romulus   t_b(1e-4)[s]  t_b(0.10)[s]  t_s[s]   f(1e-4)  f(0.10)")
for label, (t_c, y_c) in [("base", results_base["Romulus"][:2]), ("optimal", (t_opt, y_opt))]:
    t_first = time_at(t_c, y_c, 1e-4)
    t_90    = time_at(t_c, y_c, 0.10)
    t_s_c   = np.trapezoid(1 - y_c, t_c)
    print(f"  {label:8s}  {t_first:12.0f}  {t_90:12.0f}  {t_s_c:6.0f}"
          f"   {t_first / t_s_c:7.2f}  {t_90 / t_s_c:7.2f}")



# STAGE 11: Combined figure for the technical note (max 7 in x 5 in)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 5.5,
                     "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6})
fig, axs = plt.subplots(2, 2, figsize=(7, 5))
ax_a, ax_b, ax_c, ax_d = axs.flat

# ---- (a) Isotherms: data, Langmuir (solid), Sips (dashed) ----
styles = {("Romulus", "N2"): ("tab:blue", "o"),   ("Romulus", "O2"): ("tab:red", "s"),
          ("Remus", "N2"):   ("tab:orange", "^"), ("Remus", "O2"):   ("tab:green", "D")}
for (name, gas), (colour, marker) in styles.items():
    d = data[name][gas]
    qs_f, KN_f, KO_f = fits[name][:3]
    K_f = KN_f if gas == "N2" else KO_f
    P_line = np.linspace(0, d[:, 0].max() * 1.02, 300)
    ax_a.plot(d[:, 0] / 1e3, d[:, 1], marker, color=colour, ms=3, ls="none")
    ax_a.plot(P_line / 1e3, langmuir(P_line, qs_f, K_f), "-", color=colour, lw=1)
    ax_a.plot(P_line / 1e3, sips(P_line, *sips_fits[(name, gas)]), "--", color=colour, lw=0.9)
# compact legend: colour/marker = material and gas, line style = model
handles = [plt.Line2D([], [], color=c, marker=m, ms=3, ls="none",
                      label=f"{n} {g[0]}$_{g[1]}$")
           for (n, g), (c, m) in styles.items()]
handles += [plt.Line2D([], [], color="k", ls="-", lw=1, label="Langmuir fit"),
            plt.Line2D([], [], color="k", ls="--", lw=0.9, label="Sips fit")]
ax_a.legend(handles=handles, loc="upper left", frameon=False)
ax_a.set_xlabel("Pressure [kPa]")
ax_a.set_ylabel("$q$ [mol kg$^{-1}$]")
ax_a.set_title("(a) N$_2$ and O$_2$ isotherms at 303 K")

# ---- (b) Breakthrough: base case both materials + Romulus optimal ----
for name, colour in [("Romulus", "tab:blue"), ("Remus", "tab:orange")]:
    t_c, y_c, t_ET_c = results_base[name]
    ax_b.plot(t_c / 60, y_c, color=colour, lw=1.2, label=f"{name}, base")
    ax_b.plot([0, t_ET_c / 60, t_ET_c / 60, 22], [0, 0, 1, 1],
              color=colour, ls="--", lw=0.8)                  # equilibrium theory step
ax_b.plot(t_opt / 60, y_opt, color="tab:red", lw=1.2, label="Romulus, optimal")
ax_b.plot([], [], color="grey", ls="--", lw=0.8, label="Equilibrium theory")
ax_b.axhline(0.10, color="grey", ls=":", lw=0.8, label="$y_{N_2}$ = 0.1")
ax_b.set_xlim(0, 22)
ax_b.set_xlabel("Time [min]")
ax_b.set_ylabel("Outlet $y_{N_2}$ [-]")
ax_b.set_title("(b) Breakthrough curves: base case and optimal design")
ax_b.legend(loc="center", bbox_to_anchor=(0.43, 0.55), frameon=False)   # gap between curves

# ---- (c) Feed velocity, (d) column length ----
for u_case, (t_c, y_c, tET_c) in results_u.items():
    ax_c.plot(t_c / 60, y_c, lw=1.1, label=f"$u_{{in}}$ = {u_case * 1e3:.2f} mm s$^{{-1}}$")
for L_case, (t_c, y_c, tET_c) in results_L.items():
    ax_d.plot(t_c / 60, y_c, lw=1.1, label=f"L = {L_case:.2f} m")
ax_c.set_title(f"(c) {material}: effect of feed velocity (L = {L_base} m)")
ax_d.set_title(f"(d) {material}: effect of column length "
               f"($u_{{in}}$ = {u_base * 1e3:.2f} mm s$^{{-1}}$)")
for ax in (ax_c, ax_d):
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Outlet $y_{N_2}$ [-]")
    ax.legend(loc="lower right", frameon=False)

for ax in axs.flat:
    ax.grid(alpha=0.3, lw=0.5)
fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.8)
fig.savefig("Figure1.png", dpi=300)
fig.savefig("Figure1.pdf")
plt.show()
