# Mission O2: adsorbent selection for an oxygen concentrator

CHEN40461/60461 Chemical Separations for a Cleaner World, coursework 2026-27.

This code picks the better adsorbent (Romulus or Remus) for separating N2 from O2,
and uses a column model to guide the design.

## What the code does

`MissionO2.py` runs these stages in order:

1. **Parameter estimation.** Reads the isotherm data at 303 K from `Isotherm.xlsx`.
   Fits a single-site Langmuir model by nonlinear least squares (`scipy.optimize.curve_fit`).
   N2 is fitted first for qs and K_N2. O2 is then fitted for K_O2 with qs held at the
   N2 value, so the extended Langmuir model is consistent. A Sips model is also fitted,
   only to compare fit quality (R2 and RMSE).
2. **Column model.** Axially dispersed plug flow with a linear driving force (LDF) for
   the solid. Extended Langmuir isotherm for N2 with O2 competing. Discretised in space
   with the method of lines (finite differences, 400 nodes) and solved in time with
   `scipy.integrate.solve_ivp` (BDF, a stiff solver).
3. **Sensitivity study** on feed velocity and column length for Romulus.
4. **Base case** breakthrough for both materials, checked against equilibrium theory.
5. **Fraction of bed used** and length of unused bed.
6. **Optimal design** for Romulus (5 L/min, L = 0.45 m, 3.78 kg adsorbent).
7. **Results** printed as tables, and one combined figure saved as `Figure1.png` and `Figure1.pdf`.

## How to run

Keep `Isotherm.xlsx` in the same folder as `MissionO2.py`, then:

```
pip install -r requirements.txt
python MissionO2.py
```

A full run takes about 30 seconds.

## Files

| File | What it is |
|---|---|
| `MissionO2.py` | All the code: fitting, model, results and figure |
| `Isotherm.xlsx` | Isotherm data for N2 and O2 on Romulus and Remus at 303 K (Table 1) |
| `requirements.txt` | Python packages needed |
