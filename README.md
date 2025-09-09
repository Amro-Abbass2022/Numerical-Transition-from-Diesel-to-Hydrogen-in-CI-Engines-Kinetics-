# Hydrogen & Diesel-Like IC Engine Simulations (Cantera)

This repository provides reproducible Python scripts for **hydrogen** and **diesel-like** internal-combustion engine simulations using **Cantera**. It includes:
- Parametric sweeps (intake temperature, compression ratio, injected mass)
- EGR mixing and inlet-table generation
- Flow-weighted exhaust composition (e.g., **NOx ppm**)
- Performance metrics (expansion power, efficiency)
- Publication-quality figures (PNG/PDF) and an optional PPTX deck

---

## 1. Repository Structure

- `01_h2_sweep.py`  
  Hydrogen engine sweep (no plots). Varies `T_inlet = 400…600 K` (Δ=50 K) and compression ratio `ε ∈ {20, 24, 28}`; reports outlet-averaged species (NO, NO₂, N₂, H₂, H₂O) and exhaust temperature.

- `02_h2_with_egr_table.py`  
  Hydrogen engine using a **user-editable EGR inlet table**. Prints:
  `Tin, eps, EGR_%, P_kW, eta_%, NOx_in_ppm, NOx_out_ppm, H2_in_mf, H2_out_mf`.

- `03_build_egr_inlet_table.py`  
  Builds a **normalized EGR inlet composition table** from zero-EGR exhaust rows (`Tin, eps, NOx_out, …`) for EGR ∈ {0, 5, 10, 15%}.

- `04_diesel_like_ndodecane.py`  
  Diesel-type example with **n-dodecane** (simplified gaseous injection). Sweeps injector mass and prints expansion power, efficiency, CO (ppm), φ at IVC.

- `05_h2_injection_sweep.py`  
  Hydrogen (GRI-Mech 3.0) **mass-injection sweep**; prints power, efficiency, CO (ppm), and φ at IVC.

- `06_figs_power_eta_phi_and_pptx.py`  
  High-resolution figures (600 DPI):  
  *Power vs mass*, *Efficiency vs mass*, *Power vs ϕ*, *Efficiency vs ϕ*.  
  Optionally exports a PPTX (one figure per slide). Output directory is configurable via `OUT_DIR`.

- `07_temp_epsilon_effect_plots.py`  
  For **EGR = 0**:  
  *Power vs Tin* (by CR), *Efficiency vs Tin* (by CR), *Power vs CR* (by Tin), *Efficiency vs CR* (by Tin), and a combined 2×2 panel.

- `08_egr_stacked_plots.py`  
  Vertical-stacked EGR plots (CR=28 top, CR=20 bottom): *Power*, *Efficiency*, *H₂_out*, **NOx_out (ppm)**.

- `09_nox_vs_Tin_zeroEGR.py`  
  **NOx_out (ppm)** vs **Tin** at **0% EGR** for CR ∈ {20, 24, 28}.

> If you prefer a single notebook, keep these as cells. Otherwise, copy each cell block into the corresponding `.py` file.

---

## 2. Dependencies

- Python ≥ 3.10
- [Cantera](https://cantera.org/) ≥ 3.0
- NumPy, SciPy, Pandas, Matplotlib
- Optional: `python-pptx` (for slide deck export)

**Install:**
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install cantera numpy scipy pandas matplotlib python-pptx
python -c "import cantera as ct; print(ct.__version__)"  # confirm Cantera
