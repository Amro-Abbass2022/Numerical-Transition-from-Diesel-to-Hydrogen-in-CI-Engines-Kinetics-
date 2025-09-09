#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
Hydrogen IC-engine sweep (no plots):
- Fuel: H2 (gri30.yaml)
- Sweep: T_inlet = 400..600 K (step 50), epsilon = 20,24,28
- Report: NOx, N2, H2, H2O (all mole fractions), exhaust T [K]
- All numeric outputs to two decimals
"""

import cantera as ct
import numpy as np
from math import pi

# ---------------- Sweep settings ----------------
T_INLET_VALUES = np.arange(400.0, 601.0, 50.0)   # 400, 450, 500, 550, 600
EPSILON_VALUES = np.array([20.0, 24.0, 28.0])

# ---------------- Engine / model parameters ----------------
REACTION_MECHANISM = 'gri30.yaml'
COMP_AIR  = 'O2:1, N2:3.76'
COMP_FUEL = 'H2:1'

f = 3000.0 / 60.0    # rps
V_H = 0.5e-3         # m^3 displaced volume
d_piston = 0.083     # m

p_inlet   = 1.3e5    # Pa
p_outlet  = 1.2e5    # Pa
T_ambient = 300.0    # K
p_ambient = 1.0e5    # Pa

T_injector = 300.0   # K
p_injector = 1600e5  # Pa

# Valve timings
inlet_valve_coeff = 1e-6
inlet_open  = -18.0  / 180.0 * pi
inlet_close = 198.0  / 180.0 * pi

outlet_valve_coeff = 1e-6
outlet_open  = 522.0 / 180.0 * pi
outlet_close = 18.0  / 180.0 * pi

# Injector timing & mass
injector_open  = 350.0 / 180.0 * pi
injector_close = 365.0 / 180.0 * pi
injector_mass  = 1.4e-5  # kg of H2

# Integrator controls
sim_n_revolutions = 8
delta_T_max = 20.0
rtol = 1e-12
atol = 1e-16

# --------------- Helpers ---------------
def make_geometry(epsilon):
    V_oT = V_H / (epsilon - 1.0)
    A_piston = 0.25 * np.pi * d_piston**2
    stroke = V_H / A_piston
    return V_oT, A_piston, stroke

def crank_angle(t):
    return np.remainder(2.0 * np.pi * f * t, 4.0 * np.pi)

def make_piston_speed(stroke):
    def piston_speed(t):
        return - (stroke / 2.0) * 2.0*np.pi*f * np.sin(crank_angle(t))
    return piston_speed

# --------------- Single case runner ---------------
def run_case(T_inlet, epsilon):
    gas = ct.Solution(REACTION_MECHANISM)
    V_oT, A_piston, stroke = make_geometry(epsilon)
    piston_speed = make_piston_speed(stroke)

    # Cylinder
    gas.TPX = T_inlet, p_inlet, COMP_AIR
    cyl = ct.IdealGasReactor(gas)
    cyl.volume = V_oT

    # Inlet
    gas.TPX = T_inlet, p_inlet, COMP_AIR
    inlet = ct.Reservoir(gas)
    inlet_valve = ct.Valve(inlet, cyl)
    inlet_delta = np.mod(inlet_close - inlet_open, 4.0*np.pi)
    inlet_valve.valve_coeff = inlet_valve_coeff
    inlet_valve.time_function = lambda t: np.mod(crank_angle(t)-inlet_open, 4.0*np.pi) < inlet_delta

    # Injector (H2)
    gas.TPX = T_injector, p_injector, COMP_FUEL
    injector = ct.Reservoir(gas)
    injector_mfc = ct.MassFlowController(injector, cyl)
    injector_delta = np.mod(injector_close - injector_open, 4.0*np.pi)
    injector_t_open = (injector_close - injector_open) / (2.0*np.pi*f)
    injector_mfc.mass_flow_coeff = injector_mass / injector_t_open
    injector_mfc.time_function = lambda t: np.mod(crank_angle(t)-injector_open, 4.0*np.pi) < injector_delta

    # Outlet
    gas.TPX = T_ambient, p_outlet, COMP_AIR
    outlet = ct.Reservoir(gas)
    outlet_valve = ct.Valve(cyl, outlet)
    outlet_delta = np.mod(outlet_close - outlet_open, 4.0*np.pi)
    outlet_valve.valve_coeff = outlet_valve_coeff
    outlet_valve.time_function = lambda t: np.mod(crank_angle(t)-outlet_open, 4.0*np.pi) < outlet_delta

    # Ambient & piston
    gas.TPX = T_ambient, p_ambient, COMP_AIR
    ambient_air = ct.Reservoir(gas)
    piston = ct.Wall(ambient_air, cyl)
    piston.area = A_piston
    piston.velocity = piston_speed

    # Network
    sim = ct.ReactorNet([cyl])
    sim.rtol, sim.atol = rtol, atol
    cyl.set_advance_limit('temperature', delta_T_max)

    # Storage
    states = ct.SolutionArray(cyl.thermo,
                              extra=('t','ca','V','m','mdot_in','mdot_out','MW'))

    dt = 1.0/(360.0*f)
    t_stop = sim_n_revolutions/f
    while sim.time < t_stop:
        sim.advance(sim.time + dt)
        states.append(cyl.thermo.state,
                      t=sim.time, ca=crank_angle(sim.time), V=cyl.volume, m=cyl.mass,
                      mdot_in=inlet_valve.mass_flow_rate, mdot_out=outlet_valve.mass_flow_rate,
                      MW=cyl.thermo.mean_molecular_weight)

    # Outlet-averaged mole fractions
    t = states.t
    nout = states.mdot_out / states.MW
    name_to_idx = {n:k for k,n in enumerate(states.species_names)}
    Xmat = states.X

    def avg_X(name):
        k = name_to_idx.get(name, None)
        if k is None: return 0.0
        Xi = Xmat[:, k]
        num = np.trapz(nout * Xi, t); den = np.trapz(nout, t)
        return num/den if den > 0 else 0.0

    def avg_scalar(val):
        num = np.trapz(nout * val, t); den = np.trapz(nout, t)
        return num/den if den > 0 else 0.0

    NOx = avg_X('NO') + avg_X('NO2')

    return {
        'T': int(round(T_inlet)),
        'eps': int(round(epsilon)),
        'NOx': NOx,
        'N2': avg_X('N2'),
        'H2': avg_X('H2'),
        'H2O': avg_X('H2O'),
        'Texh_K': avg_scalar(states.T)
    }

# --------------- Run sweep and print results ---------------
def main():
    header = ['T','eps','NOx','N2','H2','H2O','Texh_K']
    print('\t'.join(header))
    for T_in in T_INLET_VALUES:
        for eps in EPSILON_VALUES:
            res = run_case(T_in, eps)
            line = [
                f"{res['T']}",
                f"{res['eps']}",
                f"{res['NOx']:.2e}",   # small values, scientific notation
                f"{res['N2']:.2f}",
                f"{res['H2']:.2f}",
                f"{res['H2O']:.2f}",
                f"{res['Texh_K']:.2f}",
            ]
            print('\t'.join(line))

if __name__ == '__main__':
    main()


# In[2]:


"""
Hydrogen IC-engine with EGR inlet table
- Mechanism: gri30.yaml (H2 + NO/NO2 supported)
- Fuel: H2 gas; original timings & mass kept
- Inlet per row: Tin=Tmix_K, composition = (O2_in, N2_in, H2_in, H2O_in, NO:=NOx_in)
- Prints: Tin, eps, EGR_%, P_kW, eta_%, NOx_in_ppm, NOx_out_ppm, H2_in_mf, H2_out_mf
"""

import cantera as ct
import numpy as np
import re

# ---------- Paste your full EGR inlet table here ----------
EGR_INPUT_TEXT = r"""
T = 400 K
 Tin  eps  EGR_% Tmix_K O2_in N2_in H2_in H2O_in    NOx_in
 400   20      0 400.00  0.21  0.79  0.00   0.00 0.0000000
 400   20      5 451.94  0.20  0.78  0.00   0.02 0.0000217
 400   20     10 503.88  0.19  0.77  0.00   0.03 0.0000434
 400   20     15 555.82  0.18  0.77  0.00   0.05 0.0000651
 400   24      0 400.00  0.21  0.79  0.00   0.00 0.0000000
 400   24      5 450.31  0.20  0.78  0.00   0.02 0.0000186
 400   24     10 500.61  0.19  0.77  0.00   0.03 0.0000373
 400   24     15 550.92  0.18  0.77  0.00   0.05 0.0000559
 400   28      0 400.00  0.21  0.79  0.00   0.00 0.0000000
 400   28      5 448.31  0.20  0.78  0.00   0.02 0.0000167
 400   28     10 496.61  0.19  0.77  0.00   0.03 0.0000335
 400   28     15 544.92  0.18  0.77  0.00   0.05 0.0000502

T = 450 K
 Tin  eps  EGR_% Tmix_K O2_in N2_in H2_in H2O_in    NOx_in
 450   20      0 450.00  0.21  0.79  0.00   0.00 0.0000000
 450   20      5 499.82  0.20  0.78  0.00   0.02 0.0000068
 450   20     10 549.65  0.19  0.77  0.01   0.03 0.0000137
 450   20     15 599.47  0.18  0.76  0.01   0.05 0.0000205
 450   24      0 450.00  0.21  0.79  0.00   0.00 0.0000000
 450   24      5 497.56  0.20  0.78  0.00   0.02 0.0000058
 450   24     10 545.12  0.19  0.77  0.01   0.03 0.0000116
 450   24     15 592.68  0.18  0.76  0.01   0.05 0.0000174
 450   28      0 450.00  0.21  0.79  0.00   0.00 0.0000000
 450   28      5 495.63  0.20  0.78  0.00   0.02 0.0000050
 450   28     10 541.26  0.19  0.77  0.01   0.03 0.0000101
 450   28     15 586.89  0.18  0.76  0.01   0.05 0.0000151

T = 500 K
 Tin  eps  EGR_% Tmix_K O2_in N2_in H2_in H2O_in    NOx_in
 500   20      0 500.00  0.21  0.79  0.00   0.00 0.0000000
 500   20      5 547.13  0.20  0.78  0.00   0.02 0.0000030
 500   20     10 594.26  0.19  0.77  0.01   0.03 0.0000060
 500   20     15 641.39  0.18  0.76  0.01   0.05 0.0000090
 500   24      0 500.00  0.21  0.79  0.00   0.00 0.0000000
 500   24      5 545.11  0.20  0.78  0.00   0.02 0.0000024
 500   24     10 590.21  0.19  0.77  0.01   0.03 0.0000049
 500   24     15 635.32  0.18  0.76  0.01   0.05 0.0000073
 500   28      0 500.00  0.21  0.79  0.00   0.00 0.0000000
 500   28      5 543.24  0.20  0.78  0.00   0.02 0.0000020
 500   28     10 586.48  0.19  0.77  0.01   0.03 0.0000041
 500   28     15 629.72  0.18  0.76  0.01   0.05 0.0000061

T = 550 K
 Tin  eps  EGR_% Tmix_K O2_in N2_in H2_in H2O_in    NOx_in
 550   20      0 550.00  0.21  0.79  0.00   0.00 0.0000000
 550   20      5 594.61  0.20  0.78  0.01   0.02 0.0000015
 550   20     10 639.23  0.19  0.77  0.01   0.03 0.0000030
 550   20     15 683.84  0.18  0.76  0.02   0.05 0.0000045
 550   24      0 550.00  0.21  0.79  0.00   0.00 0.0000000
 550   24      5 592.58  0.20  0.78  0.01   0.02 0.0000012
 550   24     10 635.16  0.19  0.77  0.01   0.03 0.0000024
 550   24     15 677.74  0.18  0.76  0.02   0.05 0.0000036
 550   28      0 550.00  0.21  0.79  0.00   0.00 0.0000000
 550   28      5 591.05  0.20  0.78  0.01   0.02 0.0000010
 550   28     10 632.10  0.19  0.77  0.01   0.03 0.0000020
 550   28     15 673.15  0.18  0.76  0.02   0.05 0.0000029

T = 600 K
 Tin  eps  EGR_% Tmix_K O2_in N2_in H2_in H2O_in    NOx_in
 600   20      0 600.00  0.21  0.79  0.00   0.00 0.0000000
 600   20      5 641.93  0.20  0.78  0.01   0.01 0.0000009
 600   20     10 683.87  0.19  0.77  0.01   0.03 0.0000017
 600   20     15 725.80  0.18  0.76  0.02   0.04 0.0000026
 600   24      0 600.00  0.21  0.79  0.00   0.00 0.0000000
 600   24      5 640.02  0.20  0.78  0.01   0.01 0.0000007
 600   24     10 680.03  0.19  0.77  0.01   0.03 0.0000013
 600   24     15 720.05  0.18  0.76  0.02   0.04 0.0000020
 600   28      0 600.00  0.21  0.79  0.00   0.00 0.0000000
 600   28      5 638.44  0.20  0.78  0.01   0.01 0.0000005
 600   28     10 676.88  0.19  0.77  0.01   0.03 0.0000011
 600   28     15 715.32  0.18  0.76  0.02   0.04 0.0000016
"""
# ------------------------------------------------------------

# ------------ Parse the text block into structured rows ------------
rows = []
pat = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([0-9.]+(?:e-?\d+)?)\s*$", re.I)
for line in EGR_INPUT_TEXT.splitlines():
    m = pat.match(line)
    if not m: 
        continue
    Tin, eps, EGR, Tmix, O2, N2, H2, H2O, NOx = m.groups()
    rows.append({
        "Tin": int(Tin),
        "eps": int(eps),
        "EGR_%": int(EGR),
        "Tmix": float(Tmix),
        "O2": float(O2),
        "N2": float(N2),
        "H2": float(H2),
        "H2O": float(H2O),
        "NOx": float(NOx)  # as mole fraction; will be set as NO at inlet
    })

# -------------------- Engine / model settings ---------------------
MECH = 'gri30.yaml'           # hydrogen + NOx
COMP_FUEL = 'H2:1'            # gaseous hydrogen

f = 3000.0 / 60.0             # 3000 rpm
V_H = 0.5e-3
d_piston = 0.083

p_inlet  = 1.3e5
p_outlet = 1.2e5
T_amb    = 300.0
p_amb    = 1.0e5

T_inj = 300.0
p_inj = 1600e5

inlet_valve_coeff = 1e-6
inlet_open  = -18.0/180.0*np.pi
inlet_close = 198.0/180.0*np.pi

outlet_valve_coeff = 1e-6
outlet_open  = 522.0/180.0*np.pi
outlet_close =  18.0/180.0*np.pi

injector_open  = 350.0/180.0*np.pi
injector_close = 365.0/180.0*np.pi
injector_mass  = 1.4e-5  # kg H2 (same as your earlier working H2 runs)

sim_n_revs  = 8
delta_T_max = 20.0
rtol = 1e-12
atol = 1e-16

def geometry(eps):
    V_oT = V_H/(eps-1.0)
    A_p = 0.25*np.pi*d_piston**2
    stroke = V_H/A_p
    return V_oT, A_p, stroke

def crank_angle(t): return np.remainder(2.0*np.pi*f*t, 4.0*np.pi)
def piston_speed_fn(stroke):
    def v(t): return -(stroke/2.0)*2.0*np.pi*f*np.sin(crank_angle(t))
    return v

def avg_by_nout(states, name):
    t = states.t
    nout = states.mdot_out / states.MW
    if name not in states.species_names: return 0.0
    Xi = states(name).X[:,0]
    num = np.trapz(nout * Xi, t); den = np.trapz(nout, t)
    return (num/den) if den>0 else 0.0

def run_case(Tmix, eps, comp_inlet_str):
    gas = ct.Solution(MECH)
    V_oT, A_p, stroke = geometry(eps)
    piston_speed = piston_speed_fn(stroke)

    # Cylinder at inlet mix
    gas.TPX = Tmix, p_inlet, comp_inlet_str
    cyl = ct.IdealGasReactor(gas); cyl.volume = V_oT

    # Inlet reservoir
    gas.TPX = Tmix, p_inlet, comp_inlet_str
    inlet = ct.Reservoir(gas)
    inlet_valve = ct.Valve(inlet, cyl)
    inlet_delta = np.mod(inlet_close - inlet_open, 4.0*np.pi)
    inlet_valve.valve_coeff = inlet_valve_coeff
    inlet_valve.time_function = lambda t: np.mod(crank_angle(t)-inlet_open, 4.0*np.pi) < inlet_delta

    # Fuel injector (H2 gas)
    gas.TPX = T_inj, p_inj, COMP_FUEL
    injector = ct.Reservoir(gas)
    mfc = ct.MassFlowController(injector, cyl)
    injector_delta = np.mod(injector_close - injector_open, 4.0*np.pi)
    t_open = (injector_close - injector_open)/(2.0*np.pi*f)
    mfc.mass_flow_coeff = injector_mass / t_open
    mfc.time_function = lambda t: np.mod(crank_angle(t)-injector_open, 4.0*np.pi) < injector_delta

    # Outlet
    gas.TPX = T_amb, p_outlet, "O2:0.21, N2:0.79"
    outlet = ct.Reservoir(gas)
    outlet_valve = ct.Valve(cyl, outlet)
    outlet_delta = np.mod(outlet_close - outlet_open, 4.0*np.pi)
    outlet_valve.valve_coeff = outlet_valve_coeff
    outlet_valve.time_function = lambda t: np.mod(crank_angle(t)-outlet_open, 4.0*np.pi) < outlet_delta

    # Piston
    gas.TPX = T_amb, p_amb, "O2:0.21, N2:0.79"
    amb = ct.Reservoir(gas)
    wall = ct.Wall(amb, cyl); wall.area = A_p; wall.velocity = piston_speed

    # Network
    sim = ct.ReactorNet([cyl]); sim.rtol, sim.atol = rtol, atol
    cyl.set_advance_limit('temperature', delta_T_max)

    states = ct.SolutionArray(cyl.thermo, extra=('t','V','MW','mdot_out','dWv_dt'))
    dt = 1.0/(360.0*f); t_stop = sim_n_revs/f

    while sim.time < t_stop:
        sim.advance(sim.time + dt)
        dWv_dt = -(cyl.thermo.P - amb.thermo.P)*A_p*piston_speed(sim.time)
        states.append(cyl.thermo.state, t=sim.time, V=cyl.volume,
                      MW=cyl.thermo.mean_molecular_weight,
                      mdot_out=outlet_valve.mass_flow_rate,
                      dWv_dt=dWv_dt)

    # Integrals
    t = states.t
    Q = np.trapz(states.heat_release_rate*states.V, t)  # J
    W = np.trapz(states.dWv_dt, t)                      # J
    power_kW = (W/t[-1])/1000.0 if t[-1]>0 else float('nan')
    eta_pct  = (W/Q*100.0) if Q>0 else float('nan')

    # Exhaust averages (molar-flow-weighted)
    NO_out  = avg_by_nout(states, 'NO')
    NO2_out = avg_by_nout(states, 'NO2')
    H2_out  = avg_by_nout(states, 'H2')

    NOx_out_ppm = (NO_out + NO2_out)*1e6
    return power_kW, eta_pct, H2_out, NOx_out_ppm

# ---------------------- Aligned, fixed-width print ----------------------
cols = [
    ("Tin",          4,  "d"),
    ("eps",          3,  "d"),
    ("EGR_%",        5,  "d"),
    ("P_kW",         9,  ".2f"),
    ("eta_%",        8,  ".2f"),
    ("NOx_in_ppm",  12,  ".0f"),
    ("NOx_out_ppm", 12,  ".0f"),
    ("H2_in",        7,  ".2f"),
    ("H2_out",       7,  ".2f"),
]

header = " ".join(f"{name:>{w}}" for name, w, _ in cols)
print(header)

for r in rows:
    # Build Cantera inlet string; map NOx_in entirely to NO (no extrapolation)
    comp = f"O2:{r['O2']:.8g}, N2:{r['N2']:.8g}, H2:{r['H2']:.8g}, H2O:{r['H2O']:.8g}"
    if r['NOx'] > 0:
        comp += f", NO:{r['NOx']:.8g}"

    P_kW, eta_pct, H2_out_mf, NOx_out_ppm = run_case(r['Tmix'], r['eps'], comp)

    row_vals = {
        "Tin":          r["Tin"],
        "eps":          r["eps"],
        "EGR_%":        r["EGR_%"],
        "P_kW":         P_kW,
        "eta_%":        eta_pct,
        "NOx_in_ppm":   r["NOx"] * 1e6,
        "NOx_out_ppm":  NOx_out_ppm,
        "H2_in":        r["H2"],
        "H2_out":       H2_out_mf,
    }

    line = " ".join(f"{row_vals[name]:>{w}{fmt}}" for name, w, fmt in cols)
    print(line)


# In[3]:


import pandas as pd

# ---------------- USER INPUTS ----------------
EGR_LEVELS = [0.00, 0.05, 0.10, 0.15]   # 0%, 5%, 10%, 15%
O2_AIR, N2_AIR = 0.210084, 0.789916

EXHAUST_ROWS = [
    (400,20,4.34e-04,0.63,0.03,0.34,1438.77),
    (400,24,3.73e-04,0.63,0.03,0.34,1406.11),
    (400,28,3.35e-04,0.63,0.03,0.34,1366.11),
    (450,20,1.37e-04,0.61,0.06,0.33,1446.47),
    (450,24,1.16e-04,0.61,0.06,0.33,1401.17),
    (450,28,1.01e-04,0.61,0.06,0.33,1362.57),
    (500,20,6.03e-05,0.60,0.09,0.32,1442.62),
    (500,24,4.87e-05,0.60,0.09,0.32,1402.13),
    (500,28,4.10e-05,0.60,0.09,0.32,1364.79),
    (550,20,3.03e-05,0.58,0.11,0.31,1442.26),
    (550,24,2.38e-05,0.58,0.11,0.31,1401.62),
    (550,28,1.96e-05,0.58,0.11,0.31,1371.03),
    (600,20,1.73e-05,0.56,0.14,0.30,1438.67),
    (600,24,1.34e-05,0.56,0.14,0.30,1400.33),
    (600,28,1.08e-05,0.56,0.14,0.30,1368.80),
]
# ---------------------------------------------

df = pd.DataFrame(EXHAUST_ROWS,
                  columns=["Tin","eps","NOx_out","N2_out","H2_out","H2O_out","Texh_K"])

def egr_mix_row(row, egr):
    Tin, eps = row["Tin"], row["eps"]
    NOx_e, N2_e, H2_e, H2O_e, Texh = row["NOx_out"], row["N2_out"], row["H2_out"], row["H2O_out"], row["Texh_K"]

    O2_e = max(0.0, 1.0 - (NOx_e + N2_e + H2_e + H2O_e))
    Tmix = egr*Texh + (1.0 - egr)*Tin

    O2  = egr*O2_e  + (1-egr)*O2_AIR
    N2  = egr*N2_e  + (1-egr)*N2_AIR
    H2  = egr*H2_e
    H2O = egr*H2O_e
    NOx = egr*NOx_e

    s = O2 + N2 + H2 + H2O + NOx
    if s > 0:
        O2, N2, H2, H2O, NOx = (O2/s, N2/s, H2/s, H2O/s, NOx/s)

    return {
        "Tin": int(Tin),
        "eps": int(eps),
        "EGR_%": int(round(egr*100)),
        "Tmix_K": f"{Tmix:.2f}",
        "O2_in": f"{O2:.2f}",
        "N2_in": f"{N2:.2f}",
        "H2_in": f"{H2:.2f}",
        "H2O_in": f"{H2O:.2f}",
        "NOx_in": f"{NOx:.7f}",
    }

# Build full inlet table
rows = []
for _, r in df.iterrows():
    for egr in EGR_LEVELS:
        rows.append(egr_mix_row(r, egr))
inlet = pd.DataFrame(rows)

# Print grouped by Tin
for T in sorted(inlet["Tin"].unique()):
    print(f"\nT = {T} K")
    block = inlet[inlet["Tin"]==T].sort_values(["eps","EGR_%"])
    print(block.to_string(index=False))


# In[4]:


"""
Diesel-type internal combustion engine simulation with gaseous fuel
===================================================================

The simulation uses n-dodecane as fuel, which is injected close to top dead
center. Note that this example uses numerous simplifying assumptions and
thus serves for illustration purposes only.

Requires: cantera >= 3.0, scipy >= 0.19, matplotlib >= 2.0

.. tags:: Python, combustion, thermodynamics, internal combustion engine,
          thermodynamic cycle, reactor network, plotting, pollutant formation
"""

import cantera as ct
import numpy as np
import matplotlib.pyplot as plt

# The ONLY values varied across runs (massinj):
MASS_LIST = [2.5e-5, 2.6e-5, 2.9e-5, 3.1e-5, 3.2e-5, 3.4e-5, 3.5e-5]

def run_once(injector_mass_value):
    #########################################################################
    # Input Parameters
    #########################################################################

    # reaction mechanism, kinetics type and compositions
    reaction_mechanism = 'nDodecane_Reitz.yaml'
    phase_name = 'nDodecane_IG'
    comp_air = 'o2:1, n2:3.76'
    comp_fuel = 'c12h26:1'

    f = 3000. / 60.  # engine speed [1/s] (3000 rpm)
    V_H = .5e-3      # displaced volume [m**3]
    epsilon = 20.    # compression ratio [-]
    d_piston = 0.083 # piston diameter [m]

    # turbocharger temperature, pressure, and composition
    T_inlet = 300.   # K
    p_inlet = 1.3e5  # Pa
    comp_inlet = comp_air

    # outlet pressure
    p_outlet = 1.2e5  # Pa

    # fuel properties (gaseous!)
    T_injector = 300.   # K
    p_injector = 1600e5 # Pa
    comp_injector = comp_fuel

    # ambient properties
    T_ambient = 300.   # K
    p_ambient = 1e5    # Pa
    comp_ambient = comp_air

    # Inlet valve friction coefficient, open and close timings
    inlet_valve_coeff = 1.e-6
    inlet_open  = -18. / 180. * np.pi
    inlet_close = 198. / 180. * np.pi

    # Outlet valve friction coefficient, open and close timings
    outlet_valve_coeff = 1.e-6
    outlet_open  = 522. / 180 * np.pi
    outlet_close = 18.  / 180. * np.pi

    # Fuel mass, injector open and close timings
    injector_open  = 350. / 180. * np.pi
    injector_close = 365. / 180. * np.pi
    injector_mass  = injector_mass_value  # ONLY CHANGE PER REQUEST

    # Simulation time and parameters
    sim_n_revolutions = 8
    delta_T_max = 20.
    rtol = 1.e-12
    atol = 1.e-16

    #####################################################################
    # Helpers
    #####################################################################

    def crank_angle(t):
        """Convert time to crank angle [rad], 0..4π for a 4-stroke."""
        return np.remainder(2 * np.pi * f * t, 4 * np.pi)

    def wrap2pi(x):
        return np.mod(x, 2.0*np.pi)

    def angdiff(a, b):
        """Smallest signed angle difference a-b on [-π, π]."""
        d = wrap2pi(a - b)
        if d > np.pi:
            d -= 2.0*np.pi
        return d

    #####################################################################
    # Set up IC engine Parameters and Functions
    #####################################################################

    V_oT = V_H / (epsilon - 1.)
    A_piston = .25 * np.pi * d_piston ** 2
    stroke = V_H / A_piston

    def piston_speed(t):
        """Approximate piston speed with sinusoidal velocity profile"""
        return - stroke / 2 * 2 * np.pi * f * np.sin(crank_angle(t))

    #####################################################################
    # Set up Reactor Network
    #####################################################################

    # load reaction mechanism
    gas = ct.Solution(reaction_mechanism, phase_name)

    # define initial state and set up reactor
    gas.TPX = T_inlet, p_inlet, comp_inlet
    cyl = ct.IdealGasReactor(gas)
    cyl.volume = V_oT

    # define inlet state
    gas.TPX = T_inlet, p_inlet, comp_inlet
    inlet = ct.Reservoir(gas)

    # inlet valve
    inlet_valve = ct.Valve(inlet, cyl)
    inlet_delta = np.mod(inlet_close - inlet_open, 4 * np.pi)
    inlet_valve.valve_coeff = inlet_valve_coeff
    inlet_valve.time_function = (
        lambda t: np.mod(crank_angle(t) - inlet_open, 4 * np.pi) < inlet_delta)

    # define injector state (gaseous!)
    gas.TPX = T_injector, p_injector, comp_injector
    injector = ct.Reservoir(gas)

    # injector is modeled as a mass flow controller
    injector_mfc = ct.MassFlowController(injector, cyl)
    injector_delta = np.mod(injector_close - injector_open, 4 * np.pi)
    injector_t_open = (injector_close - injector_open) / 2. / np.pi / f
    injector_mfc.mass_flow_coeff = injector_mass / injector_t_open
    injector_mfc.time_function = (
        lambda t: np.mod(crank_angle(t) - injector_open, 4 * np.pi) < injector_delta)

    # define outlet pressure (temperature and composition don't matter)
    gas.TPX = T_ambient, p_outlet, comp_ambient
    outlet = ct.Reservoir(gas)

    # outlet valve
    outlet_valve = ct.Valve(cyl, outlet)
    outlet_delta = np.mod(outlet_close - outlet_open, 4 * np.pi)
    outlet_valve.valve_coeff = outlet_valve_coeff
    outlet_valve.time_function = (
        lambda t: np.mod(crank_angle(t) - outlet_open, 4 * np.pi) < outlet_delta)

    # define ambient pressure (temperature and composition don't matter)
    gas.TPX = T_ambient, p_ambient, comp_ambient
    ambient_air = ct.Reservoir(gas)

    # piston is modeled as a moving wall
    piston = ct.Wall(ambient_air, cyl)
    piston.area = A_piston
    piston.velocity = piston_speed

    # create a reactor network containing the cylinder and limit advance step
    sim = ct.ReactorNet([cyl])
    sim.rtol, sim.atol = rtol, atol
    cyl.set_advance_limit('temperature', delta_T_max)

    #####################################################################
    # Run Simulation
    #####################################################################

    # set up output data arrays
    states = ct.SolutionArray(
        cyl.thermo,
        extra=('t', 'ca', 'V', 'm', 'mdot_in', 'mdot_out', 'dWv_dt'),
    )

    # capture variables for equivalence ratio at IVC
    got_IVC = False
    nO2_IVC = None   # kmol O2 available in-cylinder at IVC
    m_air_IVC = None # kg mixture mass in-cylinder at IVC

    # simulate with a maximum resolution of 1 deg crank angle
    dt = 1. / (360 * f)
    t_stop = sim_n_revolutions / f

    while sim.time < t_stop:
        # perform time integration
        sim.advance(sim.time + dt)

        # detect IVC (inlet just closed) once, within ~0.5 crank-deg tolerance
        ca_now = crank_angle(sim.time)
        if (not got_IVC) and abs(angdiff(ca_now, inlet_close)) < np.deg2rad(0.5):
            th = cyl.thermo
            iO2 = th.species_index('O2')
            # total kmol in cylinder = (kmol/m^3)*m^3
            n_total_kmol = th.density_mole * cyl.volume
            nO2_IVC = th.X[iO2] * n_total_kmol
            m_air_IVC = cyl.mass
            got_IVC = True

        # calculate results to be stored
        dWv_dt = - (cyl.thermo.P - ambient_air.thermo.P) * A_piston * piston_speed(sim.time)

        # append output data
        states.append(cyl.thermo.state,
                      t=sim.time, ca=crank_angle(sim.time),
                      V=cyl.volume, m=cyl.mass,
                      mdot_in=inlet_valve.mass_flow_rate,
                      mdot_out=outlet_valve.mass_flow_rate,
                      dWv_dt=dWv_dt)

    #######################################################################
    # Plot Results in matplotlib
    #######################################################################

    def ca_ticks(t):
        """Helper function converts time to rounded crank angle."""
        return np.round(crank_angle(t) * 180 / np.pi, decimals=1)

    t = states.t

    ######################################################################
    # Integral Results
    ######################################################################

    # heat release
    Q = np.trapz(states.heat_release_rate * states.V, t)
    output_str = '{:45s}{:>4.1f} {}'
    print(output_str.format('Heat release rate per cylinder (estimate):',
                            Q / t[-1] / 1000., 'kW'), flush=True)

    # expansion power
    W = np.trapz(states.dWv_dt, t)
    print(output_str.format('Expansion power per cylinder (estimate):',
                            W / t[-1] / 1000., 'kW'), flush=True)

    # efficiency
    eta = W / Q
    print(output_str.format('Efficiency (estimate):', eta * 100., '%'), flush=True)

    # CO emissions
    MW = states.mean_molecular_weight
    CO_emission = np.trapz(MW * states.mdot_out * states('CO').X[:, 0], t)
    CO_emission /= np.trapz(MW * states.mdot_out, t)
    print(output_str.format('CO emission (estimate):', CO_emission * 1.e6, 'ppm'), flush=True)

    ######################################################################
    # Equivalence ratios at IVC (robust reference for DI/EGR)
    ######################################################################

    # If we didn’t hit IVC exactly, fall back to current state (rare)
    if not got_IVC:
        th = cyl.thermo
        iO2 = th.species_index('O2')
        n_total_kmol = th.density_mole * cyl.volume
        nO2_IVC = th.X[iO2] * n_total_kmol
        m_air_IVC = cyl.mass

    # Fuel moles injected (kmol) and stoich O2 for C12H26
    MW_C12H26 = 170.334     # kg/kmol
    nF_inj = injector_mass / MW_C12H26
    a_stoich = 18.5         # mol O2 per mol fuel

    # O2-based φ (preferred when oxidizer composition varies)
    phi_O2 = (a_stoich * nF_inj) / max(nO2_IVC, 1e-30)

    # Air-based φ (traditional, assumes 'air' basis)
    AFR_stoich = 14.86  # mass air / mass fuel for dodecane (dry air ~21/79)
    phi_air = (injector_mass / max(m_air_IVC, 1e-30)) * AFR_stoich

    print(f"phi_O2(IVC)  = {phi_O2:.3f}  [O2-based]", flush=True)
    print(f"phi_air(IVC) = {phi_air:.3f}  [air-based]", flush=True)

if __name__ == "__main__":
    for m in MASS_LIST:
        print("\n==============================", flush=True)
        print(f"Injector mass (kg): {m:.7e}", flush=True)
        print("==============================", flush=True)
        try:
            run_once(m)
        except ct.CanteraError as e:
            print("Run failed with CanteraError at this injector mass.", flush=True)
            print(str(e), flush=True)


# In[5]:


"""
Diesel-type internal combustion engine simulation with gaseous fuel
===================================================================

The simulation uses hydrogen as fuel (GRI-Mech 3.0), injected close to top dead
center. Note that this example uses numerous simplifying assumptions and
thus serves for illustration purposes only.

Requires: cantera >= 3.0, scipy >= 0.19, matplotlib >= 2.0

.. tags:: Python, combustion, thermodynamics, internal combustion engine,
          thermodynamic cycle, reactor network, plotting, pollutant formation
"""

import cantera as ct
import numpy as np
import matplotlib.pyplot as plt

# The ONLY values varied across runs (massinj):
MASS_LIST = [0.6e-5, 0.8e-5, 1e-5, 1.2e-5, 1.4e-5, 1.6e-5, 1.8e-5,2e-5, 2.4e-5,2.6e-5, 2.8e-5]

def run_once(injector_mass_value):
    #########################################################################
    # Input Parameters
    #########################################################################

    # reaction mechanism, kinetics type and compositions
    reaction_mechanism = 'gri30.yaml'     # CHANGED: use GRI-Mech 3.0
    phase_name = 'gri30'                  # CHANGED: GRI30 phase
    comp_air = 'o2:1, n2:3.76'
    comp_fuel = 'H2:1'                    # CHANGED: hydrogen fuel

    f = 3000. / 60.  # engine speed [1/s] (3000 rpm)
    V_H = .5e-3      # displaced volume [m**3]
    epsilon = 20.    # compression ratio [-]
    d_piston = 0.083 # piston diameter [m]

    # turbocharger temperature, pressure, and composition
    T_inlet = 400.   # K
    p_inlet = 1.3e5  # Pa
    comp_inlet = comp_air

    # outlet pressure
    p_outlet = 1.2e5  # Pa

    # fuel properties (gaseous!)
    T_injector = 300.   # K
    p_injector = 1600e5 # Pa
    comp_injector = comp_fuel

    # ambient properties
    T_ambient = 300.   # K
    p_ambient = 1e5    # Pa
    comp_ambient = comp_air

    # Inlet valve friction coefficient, open and close timings
    inlet_valve_coeff = 1.e-6
    inlet_open  = -18. / 180. * np.pi
    inlet_close = 198. / 180. * np.pi

    # Outlet valve friction coefficient, open and close timings
    outlet_valve_coeff = 1.e-6
    outlet_open  = 522. / 180 * np.pi
    outlet_close = 18.  / 180. * np.pi

    # Fuel mass, injector open and close timings
    injector_open  = 350. / 180. * np.pi
    injector_close = 365. / 180. * np.pi
    injector_mass  = injector_mass_value  # ONLY CHANGE PER REQUEST

    # Simulation time and parameters
    sim_n_revolutions = 8
    delta_T_max = 20.
    rtol = 1.e-12
    atol = 1.e-16

    #####################################################################
    # Helpers
    #####################################################################

    def crank_angle(t):
        """Convert time to crank angle [rad], 0..4π for a 4-stroke."""
        return np.remainder(2 * np.pi * f * t, 4 * np.pi)

    def wrap2pi(x):
        return np.mod(x, 2.0*np.pi)

    def angdiff(a, b):
        """Smallest signed angle difference a-b on [-π, π]."""
        d = wrap2pi(a - b)
        if d > np.pi:
            d -= 2.0*np.pi
        return d

    #####################################################################
    # Set up IC engine Parameters and Functions
    #####################################################################

    V_oT = V_H / (epsilon - 1.)
    A_piston = .25 * np.pi * d_piston ** 2
    stroke = V_H / A_piston

    def piston_speed(t):
        """Approximate piston speed with sinusoidal velocity profile"""
        return - stroke / 2 * 2 * np.pi * f * np.sin(crank_angle(t))

    #####################################################################
    # Set up Reactor Network
    #####################################################################

    # load reaction mechanism
    gas = ct.Solution(reaction_mechanism, phase_name)

    # define initial state and set up reactor
    gas.TPX = T_inlet, p_inlet, comp_inlet
    cyl = ct.IdealGasReactor(gas)
    cyl.volume = V_oT

    # define inlet state
    gas.TPX = T_inlet, p_inlet, comp_inlet
    inlet = ct.Reservoir(gas)

    # inlet valve
    inlet_valve = ct.Valve(inlet, cyl)
    inlet_delta = np.mod(inlet_close - inlet_open, 4 * np.pi)
    inlet_valve.valve_coeff = inlet_valve_coeff
    inlet_valve.time_function = (
        lambda t: np.mod(crank_angle(t) - inlet_open, 4 * np.pi) < inlet_delta)

    # define injector state (gaseous!)
    gas.TPX = T_injector, p_injector, comp_injector
    injector = ct.Reservoir(gas)

    # injector is modeled as a mass flow controller
    injector_mfc = ct.MassFlowController(injector, cyl)
    injector_delta = np.mod(injector_close - injector_open, 4 * np.pi)
    injector_t_open = (injector_close - injector_open) / 2. / np.pi / f
    injector_mfc.mass_flow_coeff = injector_mass / injector_t_open
    injector_mfc.time_function = (
        lambda t: np.mod(crank_angle(t) - injector_open, 4 * np.pi) < injector_delta)

    # define outlet pressure (temperature and composition don't matter)
    gas.TPX = T_ambient, p_outlet, comp_ambient
    outlet = ct.Reservoir(gas)

    # outlet valve
    outlet_valve = ct.Valve(cyl, outlet)
    outlet_delta = np.mod(outlet_close - outlet_open, 4 * np.pi)
    outlet_valve.valve_coeff = outlet_valve_coeff
    outlet_valve.time_function = (
        lambda t: np.mod(crank_angle(t) - outlet_open, 4 * np.pi) < outlet_delta)

    # define ambient pressure (temperature and composition don't matter)
    gas.TPX = T_ambient, p_ambient, comp_ambient
    ambient_air = ct.Reservoir(gas)

    # piston is modeled as a moving wall
    piston = ct.Wall(ambient_air, cyl)
    piston.area = A_piston
    piston.velocity = piston_speed

    # create a reactor network containing the cylinder and limit advance step
    sim = ct.ReactorNet([cyl])
    sim.rtol, sim.atol = rtol, atol
    cyl.set_advance_limit('temperature', delta_T_max)

    #####################################################################
    # Run Simulation
    #####################################################################

    # set up output data arrays
    states = ct.SolutionArray(
        cyl.thermo,
        extra=('t', 'ca', 'V', 'm', 'mdot_in', 'mdot_out', 'dWv_dt'),
    )

    # capture variables for equivalence ratio at IVC
    got_IVC = False
    nO2_IVC = None   # kmol O2 available in-cylinder at IVC
    m_air_IVC = None # kg mixture mass in-cylinder at IVC

    # simulate with a maximum resolution of 1 deg crank angle
    dt = 1. / (360 * f)
    t_stop = sim_n_revolutions / f

    while sim.time < t_stop:
        # perform time integration
        sim.advance(sim.time + dt)

        # detect IVC (inlet just closed) once, within ~0.5 crank-deg tolerance
        ca_now = crank_angle(sim.time)
        if (not got_IVC) and abs(angdiff(ca_now, inlet_close)) < np.deg2rad(0.5):
            th = cyl.thermo
            iO2 = th.species_index('O2')
            # total kmol in cylinder = (kmol/m^3)*m^3
            n_total_kmol = th.density_mole * cyl.volume
            nO2_IVC = th.X[iO2] * n_total_kmol
            m_air_IVC = cyl.mass
            got_IVC = True

        # calculate results to be stored
        dWv_dt = - (cyl.thermo.P - ambient_air.thermo.P) * A_piston * piston_speed(sim.time)

        # append output data
        states.append(cyl.thermo.state,
                      t=sim.time, ca=crank_angle(t=sim.time),
                      V=cyl.volume, m=cyl.mass,
                      mdot_in=inlet_valve.mass_flow_rate,
                      mdot_out=outlet_valve.mass_flow_rate,
                      dWv_dt=dWv_dt)

    #######################################################################
    # Plot Results in matplotlib
    #######################################################################

    def ca_ticks(t):
        """Helper function converts time to rounded crank angle."""
        return np.round(crank_angle(t) * 180 / np.pi, decimals=1)

    t = states.t

    ######################################################################
    # Integral Results
    ######################################################################

    # heat release
    Q = np.trapz(states.heat_release_rate * states.V, t)
    output_str = '{:45s}{:>4.1f} {}'
    print(output_str.format('Heat release rate per cylinder (estimate):',
                            Q / t[-1] / 1000., 'kW'), flush=True)

    # expansion power
    W = np.trapz(states.dWv_dt, t)
    print(output_str.format('Expansion power per cylinder (estimate):',
                            W / t[-1] / 1000., 'kW'), flush=True)

    # efficiency
    eta = W / Q
    print(output_str.format('Efficiency (estimate):', eta * 100., '%'), flush=True)

    # CO emissions
    MW = states.mean_molecular_weight
    CO_emission = np.trapz(MW * states.mdot_out * states('CO').X[:, 0], t)
    CO_emission /= np.trapz(MW * states.mdot_out, t)
    print(output_str.format('CO emission (estimate):', CO_emission * 1.e6, 'ppm'), flush=True)

    ######################################################################
    # Equivalence ratios at IVC (robust reference for DI/EGR)
    ######################################################################

    # If we didn’t hit IVC exactly, fall back to current state (rare)
    if not got_IVC:
        th = cyl.thermo
        iO2 = th.species_index('O2')
        n_total_kmol = th.density_mole * cyl.volume
        nO2_IVC = th.X[iO2] * n_total_kmol
        m_air_IVC = cyl.mass

    # Fuel moles injected (kmol) and stoich O2 for H2
    MW_H2 = 2.01588      # kg/kmol  (CHANGED for H2)
    nF_inj = injector_mass / MW_H2
    a_stoich = 0.5       # mol O2 per mol H2 (H2 + 0.5 O2 -> H2O)

    # O2-based φ (preferred when oxidizer composition varies)
    phi_O2 = (a_stoich * nF_inj) / max(nO2_IVC, 1e-30)

    # Air-based φ (mass air / mass fuel at stoich for H2 ≈ 34.3)
    AFR_stoich = 34.3    # (CHANGED for H2)
    phi_air = (injector_mass / max(m_air_IVC, 1e-30)) * AFR_stoich

    print(f"phi_O2(IVC)  = {phi_O2:.3f}  [O2-based]", flush=True)
    print(f"phi_air(IVC) = {phi_air:.3f}  [air-based]", flush=True)

if __name__ == "__main__":
    for m in MASS_LIST:
        print("\n==============================", flush=True)
        print(f"Injector mass (kg): {m:.7e}", flush=True)
        print("==============================", flush=True)
        try:
            run_once(m)
        except ct.CanteraError as e:
            print("Run failed with CanteraError at this injector mass.", flush=True)
            print(str(e), flush=True)


# In[ ]:


# -*- coding: utf-8 -*-
"""
Generate high-resolution figures (bars + fitted curves) and export
each figure to PNG/PDF (600 DPI) and to a PowerPoint deck with
one figure per slide.

Output folder:
C:\Hydrogen paper  DPI optimization\MDPI fuel\submission3\results
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# -----------------------------
# Configuration
# -----------------------------
OUT_DIR = Path(r"C:\Hydrogen paper  DPI optimization\MDPI fuel\submission3\results")
DPI = 600
FIGSIZE = (9, 6)  # inches; at 600 DPI this is very high-res
plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 11,
})

# Try to import python-pptx (optional)
pptx_available = True
try:
    from pptx import Presentation
    from pptx.util import Inches
except Exception:
    pptx_available = False

# -----------------------------
# Your data (as provided)
# -----------------------------
# Hydrogen
mass_h2 = np.array([6.0e-06, 8.0e-06, 1.0e-05, 1.2e-05, 1.4e-05,
                    1.6e-05, 1.8e-05, 2.0e-05, 2.4e-05, 2.6e-05, 2.8e-05])
W_h2    = np.array([9.9,     13.0,    16.2,    19.3,    21.0,
                    21.4,    16.7,    17.1,    17.7,    12.8,    7.2 ])
eta_h2  = np.array([53.7,    53.1,    53.6,    51.2,    51.5,
                    52.9,    55.6,    55.5,    60.0,    59.8,    66.4])
phi_h2  = np.array([0.446,   0.595,   0.743,   0.892,   1.040,
                    1.189,   1.338,   1.486,   1.784,   1.932,   2.081])

# Dodecane
mass_c12 = np.array([2.5e-05, 2.6e-05, 2.9e-05, 3.1e-05,
                     3.2e-05, 3.4e-05, 3.5e-05])
W_c12    = np.array([14.6,    15.2,    16.9,    18.0,    18.5,    19.5,    20.0])
eta_c12  = np.array([56.9,    52.9,    52.8,    52.8,    55.2,    50.5,    55.0])
phi_c12  = np.array([0.672,   0.698,   0.779,   0.833,   0.860,   0.913,   0.940])

# Convert to micrograms (×10⁻⁶ kg) for the mass-axis display
mass_h2_u = mass_h2 * 1e6
mass_c12_u = mass_c12 * 1e6

# -----------------------------
# Helpers
# -----------------------------
def quad(x, a, b, c):
    return a*x**2 + b*x + c

def fit_curve(x_data, y_data, n=300):
    """Quadratic fit with smooth curve."""
    popt, _ = curve_fit(quad, x_data, y_data)
    x_fit = np.linspace(float(np.min(x_data)), float(np.max(x_data)), n)
    y_fit = quad(x_fit, *popt)
    return x_fit, y_fit

def save_png_pdf(fig, basename: str):
    """Save figure to PNG and PDF in OUT_DIR with the given basename."""
    png_path = OUT_DIR / f"{basename}.png"
    pdf_path = OUT_DIR / f"{basename}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    return png_path

# Ensure output folder exists
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Collect figure paths for PPTX
slides = []  # list of (title, image_path)

# -----------------------------
# 1) Expansion Power vs Fuel Mass
# -----------------------------
fig1 = plt.figure(figsize=FIGSIZE)
ax = fig1.gca()

# Bars (Hydrogen & Dodecane)
ax.bar(mass_h2_u, W_h2, width=0.25, color="#4DA8DA", alpha=0.75, label="Hydrogen (data)")
ax.bar(mass_c12_u, W_c12, width=0.25, color="#FF914D", alpha=0.75, label="Dodecane (data)")

# Fitted curves
xh, yh = fit_curve(mass_h2_u, W_h2)
xc, yc = fit_curve(mass_c12_u, W_c12)
ax.plot(xh, yh, color="#0A4A7A", lw=3, label="Hydrogen (fit)")
ax.plot(xc, yc, color="#B10026", lw=3, label="Dodecane (fit)")

ax.set_xlabel("Fuel mass injected (×10⁻⁶ kg)")
ax.set_ylabel("Expansion power (kW)")
ax.set_title("Expansion Power vs Fuel Mass")
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(frameon=False)

img1 = save_png_pdf(fig1, "plot_power_vs_mass")
slides.append(("Expansion Power vs Fuel Mass", img1))
plt.close(fig1)

# -----------------------------
# 2) Efficiency vs Fuel Mass
# -----------------------------
fig2 = plt.figure(figsize=FIGSIZE)
ax = fig2.gca()

ax.bar(mass_h2_u, eta_h2, width=0.25, color="#4DA8DA", alpha=0.75, label="Hydrogen (data)")
ax.bar(mass_c12_u, eta_c12, width=0.25, color="#FF914D", alpha=0.75, label="Dodecane (data)")

xh, yh = fit_curve(mass_h2_u, eta_h2)
xc, yc = fit_curve(mass_c12_u, eta_c12)
ax.plot(xh, yh, color="#0A4A7A", lw=3, label="Hydrogen (fit)")
ax.plot(xc, yc, color="#B10026", lw=3, label="Dodecane (fit)")

ax.set_xlabel("Fuel mass injected (×10⁻⁶ kg)")
ax.set_ylabel("Efficiency (%)")
ax.set_title("Efficiency vs Fuel Mass")
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(frameon=False)

img2 = save_png_pdf(fig2, "plot_eta_vs_mass")
slides.append(("Efficiency vs Fuel Mass", img2))
plt.close(fig2)

# -----------------------------
# 3) Expansion Power vs ϕ
# -----------------------------
fig3 = plt.figure(figsize=FIGSIZE)
ax = fig3.gca()

# Bar widths tuned for readability given different sampling densities
ax.bar(phi_h2, W_h2, width=0.04, color="#4DA8DA", alpha=0.75, label="Hydrogen (data)")
ax.bar(phi_c12, W_c12, width=0.015, color="#FF914D", alpha=0.75, label="Dodecane (data)")

xh, yh = fit_curve(phi_h2, W_h2)
xc, yc = fit_curve(phi_c12, W_c12)
ax.plot(xh, yh, color="#0A4A7A", lw=3, label="Hydrogen (fit)")
ax.plot(xc, yc, color="#B10026", lw=3, label="Dodecane (fit)")

ax.set_xlabel("ϕ (Based on Actual consumed Oxygen & Air in combustion)")
ax.set_ylabel("Expansion power (kW)")
ax.set_title("Expansion Power vs ϕ")
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(frameon=False)

img3 = save_png_pdf(fig3, "plot_power_vs_phi")
slides.append(("Expansion Power vs ϕ", img3))
plt.close(fig3)

# -----------------------------
# 4) Efficiency vs ϕ
# -----------------------------
fig4 = plt.figure(figsize=FIGSIZE)
ax = fig4.gca()

ax.bar(phi_h2, eta_h2, width=0.04, color="#4DA8DA", alpha=0.75, label="Hydrogen (data)")
ax.bar(phi_c12, eta_c12, width=0.015, color="#FF914D", alpha=0.75, label="Dodecane (data)")

xh, yh = fit_curve(phi_h2, eta_h2)
xc, yc = fit_curve(phi_c12, eta_c12)
ax.plot(xh, yh, color="#0A4A7A", lw=3, label="Hydrogen (fit)")
ax.plot(xc, yc, color="#B10026", lw=3, label="Dodecane (fit)")

ax.set_xlabel("ϕ (Based on Actual consumed Oxygen & Air in combustion)")
ax.set_ylabel("Efficiency (%)")
ax.set_title("Efficiency vs ϕ")
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(frameon=False)

img4 = save_png_pdf(fig4, "plot_eta_vs_phi")
slides.append(("Efficiency vs ϕ", img4))
plt.close(fig4)

# -----------------------------
# Build a PPTX deck with 1 slide per figure
# -----------------------------
if pptx_available:
    prs = Presentation()
    # Use a blank layout
    blank_layout = prs.slide_layouts[6]

    for title, img_path in slides:
        slide = prs.slides.add_slide(blank_layout)
        # Add title textbox
        tx_box = slide.shapes.add_textbox(left=Inches(0.5), top=Inches(0.3), width=Inches(12), height=Inches(0.7))
        tf = tx_box.text_frame
        tf.text = title

        # Add image (fit roughly full slide width)
        slide.shapes.add_picture(str(img_path), left=Inches(0.5), top=Inches(1.1), width=Inches(12.0))

    pptx_path = OUT_DIR / "results_slides.pptx"
    prs.save(pptx_path)
    print(f"Saved: {pptx_path}")
else:
    print("python-pptx not installed; skipped PPTX creation. (pip install python-pptx)")

print("\nAll done.")


# In[1]:


# -*- coding: utf-8 -*-
"""
Generate EGR=0 temperature & epsilon (compression ratio) effect plots:
 - Power vs Tin   (for each CR)
 - Efficiency vs Tin (for each CR)
 - Power vs CR    (for each Tin)
 - Efficiency vs CR (for each Tin)
Also exports a combined 2×2 multi-panel figure.

Outputs (PNG + PDF, 600 DPI) to:
C:\Hydrogen paper  DPI optimization\MDPI fuel\submission3\results\temp epson effect
"""

import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------
# Output configuration
# -------------------------
OUT_DIR = Path(r"C:\Hydrogen paper  DPI optimization\MDPI fuel\submission3\results\temp epson effect")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600
plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 12,
})

# -------------------------
# EGR = 0 dataset (from user)
# -------------------------
data = [
    [400, 20, 21.00, 52.71],
    [400, 24, 21.73, 53.80],
    [400, 28, 22.37, 55.97],
    [450, 20, 19.36, 51.48],
    [450, 24, 20.09, 52.47],
    [450, 28, 20.69, 55.33],
    [500, 20, 18.01, 51.64],
    [500, 24, 18.70, 54.23],
    [500, 28, 19.25, 55.40],
    [550, 20, 16.84, 52.29],
    [550, 24, 17.49, 54.96],
    [550, 28, 18.00, 57.73],
    [600, 20, 15.83, 52.15],
    [600, 24, 16.44, 55.30],
    [600, 28, 16.92, 57.41],
]
df = pd.DataFrame(data, columns=["Tin", "CR", "Power_kW", "Eta_pct"])

# -------------------------
# Helpers
# -------------------------
def savefig(fig, basename: str):
    png = OUT_DIR / f"{basename}.png"
    pdf = OUT_DIR / f"{basename}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")

# -------------------------
# 1) Power vs Tin (by CR)
# -------------------------
fig1, ax1 = plt.subplots(figsize=(8, 6))
for cr in sorted(df["CR"].unique()):
    sub = df[df["CR"] == cr]
    ax1.plot(sub["Tin"], sub["Power_kW"], marker="o", linewidth=2, label=f"CR={cr}")
ax1.set_xlabel("Intake Temperature, Tin (K)")
ax1.set_ylabel("Expansion Power (kW)")
ax1.set_title("Effect of Intake Temperature on Power (EGR = 0)")
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend(frameon=False)
savefig(fig1, "power_vs_Tin")
plt.close(fig1)

# -------------------------
# 2) Efficiency vs Tin (by CR)
# -------------------------
fig2, ax2 = plt.subplots(figsize=(8, 6))
for cr in sorted(df["CR"].unique()):
    sub = df[df["CR"] == cr]
    ax2.plot(sub["Tin"], sub["Eta_pct"], marker="s", linewidth=2, label=f"CR={cr}")
ax2.set_xlabel("Intake Temperature, Tin (K)")
ax2.set_ylabel("Efficiency (%)")
ax2.set_title("Effect of Intake Temperature on Efficiency (EGR = 0)")
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.legend(frameon=False)
savefig(fig2, "eta_vs_Tin")
plt.close(fig2)

# -------------------------
# 3) Power vs CR (by Tin)
# -------------------------
fig3, ax3 = plt.subplots(figsize=(8, 6))
for tin in sorted(df["Tin"].unique()):
    sub = df[df["Tin"] == tin]
    ax3.plot(sub["CR"], sub["Power_kW"], marker="^", linewidth=2, label=f"Tin={tin} K")
ax3.set_xlabel("Compression Ratio, ε")
ax3.set_ylabel("Expansion Power (kW)")
ax3.set_title("Effect of Compression Ratio on Power (EGR = 0)")
ax3.grid(True, linestyle="--", alpha=0.6)
ax3.legend(frameon=False)
savefig(fig3, "power_vs_CR")
plt.close(fig3)

# -------------------------
# 4) Efficiency vs CR (by Tin)
# -------------------------
fig4, ax4 = plt.subplots(figsize=(8, 6))
for tin in sorted(df["Tin"].unique()):
    sub = df[df["Tin"] == tin]
    ax4.plot(sub["CR"], sub["Eta_pct"], marker="d", linewidth=2, label=f"Tin={tin} K")
ax4.set_xlabel("Compression Ratio, ε")
ax4.set_ylabel("Efficiency (%)")
ax4.set_title("Effect of Compression Ratio on Efficiency (EGR = 0)")
ax4.grid(True, linestyle="--", alpha=0.6)
ax4.legend(frameon=False)
savefig(fig4, "eta_vs_CR")
plt.close(fig4)

# -------------------------
# 5) Combined 2×2 panel
# -------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Power vs Tin
ax = axes[0, 0]
for cr in sorted(df["CR"].unique()):
    sub = df[df["CR"] == cr]
    ax.plot(sub["Tin"], sub["Power_kW"], marker="o", linewidth=2, label=f"CR={cr}")
ax.set_xlabel("Tin (K)"); ax.set_ylabel("Power (kW)")
ax.set_title("Power vs Tin (EGR = 0)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=False, fontsize=9)

# Eta vs Tin
ax = axes[0, 1]
for cr in sorted(df["CR"].unique()):
    sub = df[df["CR"] == cr]
    ax.plot(sub["Tin"], sub["Eta_pct"], marker="s", linewidth=2, label=f"CR={cr}")
ax.set_xlabel("Tin (K)"); ax.set_ylabel("Efficiency (%)")
ax.set_title("Efficiency vs Tin (EGR = 0)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=False, fontsize=9)

# Power vs CR
ax = axes[1, 0]
for tin in sorted(df["Tin"].unique()):
    sub = df[df["Tin"] == tin]
    ax.plot(sub["CR"], sub["Power_kW"], marker="^", linewidth=2, label=f"Tin={tin} K")
ax.set_xlabel("Compression Ratio, ε"); ax.set_ylabel("Power (kW)")
ax.set_title("Power vs ε (EGR = 0)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=False, fontsize=9)

# Eta vs CR
ax = axes[1, 1]
for tin in sorted(df["Tin"].unique()):
    sub = df[df["Tin"] == tin]
    ax.plot(sub["CR"], sub["Eta_pct"], marker="d", linewidth=2, label=f"Tin={tin} K")
ax.set_xlabel("Compression Ratio, ε"); ax.set_ylabel("Efficiency (%)")
ax.set_title("Efficiency vs ε (EGR = 0)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=False, fontsize=9)

plt.tight_layout()
savefig(fig, "temp_epsilon_effect_2x2_panel")
plt.close(fig)

print("All figures saved.")


# In[7]:


# -*- coding: utf-8 -*-
"""
Create vertical-stacked EGR plots (CR=28 on top, CR=20 on bottom)
for Power, Efficiency, H2_out, and NOx_out.

Saves PNG + PDF at 600 DPI to:
C:\Hydrogen paper  DPI optimization\MDPI fuel\submission3\results\EGR
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------------------
# Output configuration
# ----------------------------
OUT_DIR = Path(r"C:\Hydrogen paper  DPI optimization\MDPI fuel\submission3\results\EGR")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DPI = 600
plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 11,
})

# ----------------------------
# Data table (as provided)
# ----------------------------
rows = [
    [400,20,0,21.00,52.71,0,433,0.00,0.03],
    [400,20,5,18.60,52.64,22,65,0.00,0.07],
    [400,20,10,16.69,52.32,43,15,0.00,0.11],
    [400,20,15,14.78,54.84,65,4,0.00,0.16],
    [400,24,0,21.73,53.80,0,371,0.00,0.03],
    [400,24,5,19.35,53.79,19,55,0.00,0.07],
    [400,24,10,17.41,55.94,37,12,0.00,0.11],
    [400,24,15,15.57,55.57,56,3,0.00,0.15],
    [400,28,0,22.37,55.97,0,332,0.00,0.03],
    [400,28,5,20.04,55.70,17,48,0.00,0.07],
    [400,28,10,18.11,57.24,34,10,0.00,0.11],
    [400,28,15,16.13,58.95,50,2,0.00,0.15],
    [450,20,0,19.36,51.48,0,137,0.00,0.06],
    [450,20,5,17.34,51.78,7,30,0.00,0.10],
    [450,20,10,15.50,51.84,14,7,0.01,0.15],
    [450,20,15,13.90,54.18,20,3,0.01,0.18],
    [450,24,0,20.09,52.47,0,116,0.00,0.06],
    [450,24,5,18.06,55.54,6,25,0.00,0.10],
    [450,24,10,16.19,56.67,12,6,0.01,0.14],
    [450,24,15,14.66,55.10,17,2,0.01,0.18],
    [450,28,0,20.69,55.33,0,100,0.00,0.06],
    [450,28,5,18.64,57.25,5,21,0.00,0.10],
    [450,28,10,16.82,58.20,10,4,0.01,0.14],
    [450,28,15,15.22,57.72,15,1,0.01,0.18],
    [500,20,0,18.01,51.64,0,60,0.00,0.09],
    [500,20,5,16.27,52.53,3,16,0.00,0.12],
    [500,20,10,14.62,51.70,6,5,0.01,0.17],
    [500,20,15,13.21,54.77,9,2,0.01,0.20],
    [500,24,0,18.70,54.23,0,48,0.00,0.09],
    [500,24,5,16.94,55.45,2,13,0.00,0.12],
    [500,24,10,15.26,55.96,5,4,0.01,0.17],
    [500,24,15,13.83,54.82,7,2,0.01,0.20],
    [500,28,0,19.25,55.40,0,41,0.00,0.09],
    [500,28,5,17.48,56.53,2,10,0.00,0.12],
    [500,28,10,15.79,56.78,4,3,0.01,0.16],
    [500,28,15,14.44,59.97,6,1,0.01,0.19],
    [550,20,0,16.84,52.29,0,30,0.00,0.11],
    [550,20,5,15.11,53.55,2,8,0.01,0.16],
    [550,20,10,13.84,54.03,3,4,0.01,0.19],
    [550,20,15,12.31,54.78,4,2,0.02,0.23],
    [550,24,0,17.49,54.96,0,24,0.00,0.11],
    [550,24,5,15.73,55.72,1,6,0.01,0.16],
    [550,24,10,14.45,56.47,2,3,0.01,0.19],
    [550,24,15,12.90,54.27,4,2,0.02,0.23],
    [550,28,0,18.00,57.73,0,19,0.00,0.11],
    [550,28,5,16.23,55.57,1,5,0.01,0.16],
    [550,28,10,14.93,56.71,2,3,0.01,0.18],
    [550,28,15,13.46,60.27,3,1,0.02,0.22],
    [600,20,0,15.83,52.15,0,17,0.00,0.14],
    [600,20,5,14.38,52.76,1,6,0.01,0.18],
    [600,20,10,13.15,55.28,2,3,0.01,0.21],
    [600,20,15,11.82,52.87,3,2,0.02,0.24],
    [600,24,0,16.44,55.30,0,13,0.00,0.14],
    [600,24,5,14.97,53.00,1,5,0.01,0.18],
    [600,24,10,13.73,56.19,1,3,0.01,0.21],
    [600,24,15,12.38,56.41,2,2,0.02,0.24],
    [600,28,0,16.92,57.41,0,11,0.00,0.14],
    [600,28,5,15.44,57.75,0,4,0.01,0.18],
    [600,28,10,14.18,59.40,1,2,0.01,0.20],
    [600,28,15,12.83,57.60,2,2,0.02,0.24],
]
df = pd.DataFrame(rows, columns=[
    "Tin","CR","EGR","Power_kW","Eta_pct","NOx_in_ppm","NOx_out_ppm","H2_in_mf","H2_out_mf"
])

# ----------------------------
# Plot helper: vertical stack CR=28 (top) & CR=20 (bottom)
# ----------------------------
def stacked_cr28_cr20(metric, ylabel, title, basename):
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 9.5), sharex=True)
    # Top: CR=28
    ax_top = axes[0]
    for tin in sorted(df["Tin"].unique()):
        sub = df[(df["CR"]==28) & (df["Tin"]==tin)].sort_values("EGR")
        ax_top.plot(sub["EGR"], sub[metric], marker="o", linewidth=2, label=f"Tin={tin} K")
    ax_top.set_title(f"{title} — CR=28", pad=8)
    ax_top.set_ylabel(ylabel)
    ax_top.grid(True, linestyle="--", alpha=0.6)
    ax_top.legend(frameon=False)

    # Bottom: CR=20
    ax_bot = axes[1]
    for tin in sorted(df["Tin"].unique()):
        sub = df[(df["CR"]==20) & (df["Tin"]==tin)].sort_values("EGR")
        ax_bot.plot(sub["EGR"], sub[metric], marker="o", linewidth=2, label=f"Tin={tin} K")
    ax_bot.set_title(f"{title} — CR=20", pad=8)
    ax_bot.set_xlabel("EGR (%)")
    ax_bot.set_ylabel(ylabel)
    ax_bot.grid(True, linestyle="--", alpha=0.6)
    ax_bot.legend(frameon=False)

    plt.tight_layout()
    png = OUT_DIR / f"{basename}.png"
    pdf = OUT_DIR / f"{basename}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png}\nSaved: {pdf}")

# ----------------------------
# Build the four requested figures
# ----------------------------
stacked_cr28_cr20("Power_kW",   "Expansion Power (kW)",   "Power vs EGR",        "EGR_stacked_power_CR28_CR20")
stacked_cr28_cr20("Eta_pct",    "Efficiency (%)",         "Efficiency vs EGR",   "EGR_stacked_eta_CR28_CR20")
stacked_cr28_cr20("H2_out_mf",  "H₂_out (mole fraction)", "H₂_out vs EGR",       "EGR_stacked_H2out_CR28_CR20")
stacked_cr28_cr20("NOx_out_ppm","NOx_out (ppm)",          "NOx_out vs EGR",      "EGR_stacked_NOxout_CR28_CR20")

print("All figures written to:", OUT_DIR)


# In[8]:


import pandas as pd
import matplotlib.pyplot as plt
import os

# Data provided
data = [
    (400, 20, 0, 433),
    (400, 24, 0, 371),
    (400, 28, 0, 332),
    (450, 20, 0, 137),
    (450, 24, 0, 116),
    (450, 28, 0, 100),
    (500, 20, 0, 60),
    (500, 24, 0, 48),
    (500, 28, 0, 41),
    (550, 20, 0, 30),
    (550, 24, 0, 24),
    (550, 28, 0, 19),
    (600, 20, 0, 17),
    (600, 24, 0, 13),
    (600, 28, 0, 11),
]

df = pd.DataFrame(data, columns=["Tin", "CR", "EGR", "NOx_out_ppm"])

# Filter for zero EGR
df0 = df[df["EGR"] == 0]

# Plot
plt.figure(figsize=(8,6), dpi=300)
for cr in sorted(df0["CR"].unique()):
    subset = df0[df0["CR"] == cr]
    plt.plot(subset["Tin"], subset["NOx_out_ppm"], marker='o', label=f"CR = {cr}")

plt.xlabel("Intake Temperature, Tin (K)", fontsize=12)
plt.ylabel("NOx Emissions (ppm)", fontsize=12)
plt.title("NOx vs Intake Temperature (0% EGR)", fontsize=14, weight='bold')
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

# Save to folder
out_dir = r"C:\Hydrogen paper  DPI optimization\MDPI fuel\submission3\results\EGR"
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "NOx_vs_Tin_0EGR.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight")

print(f"Plot saved to: {out_path}")


# In[ ]:




