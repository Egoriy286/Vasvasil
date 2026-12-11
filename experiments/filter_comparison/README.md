# Filter comparison on Vasvasil / PErKNSNoise.py

## Run

```bash
cd experiments/filter_comparison
python -m pip install numpy "scipy>=1.10" matplotlib
python experiment.py
```

The experiment preserves the original boundary update and spatial/time discretization; the homogeneous forward operator is evaluated equivalently via DST-I. It solves the original retrospective problem (terminal field, no integral observation). Noise is uniform in [-0.0005, 0.0005], endpoints exact, seeds 42–71. All methods use the same samples. CG runs for at most 7 steps (or residual norm <1e-14); an additional 4-step diagnostic is included.

Parameters are fixed exploratory settings, not optimized. The clean terminal field is generated on the same grid (inverse crime). The original SG(31,15) SciPy result fails numerically; stable SG is included to distinguish this from filter behavior. DST cutoff subtracts the known forward solution from the initial guess and retains consecutive low modes until the first magnitude below three noise standard deviations (not a universal cutoff rule).

## Outputs

- `results.csv`: relative errors as fractions, not percentages; means and sample standard deviations across 30 seeds.
- `recovery.png`: initial-condition reconstruction at four CG steps.
- `initial_error.png`: reconstruction error.
- `data_error.png`: filtered terminal-data error.
- `comparison.png`: comparison of mean errors and standard deviations.
- `iterations.png`: convergence history through seven CG steps.

The PNG plots are generated locally by the script. All graph errors use seed 42 except comparison (30 seeds). The recovery and error plots use four CG steps.

Original: [PErKNSNoise.py](../../PErKNSNoise.py).
Related paper: https://doi.org/10.33048/SIBJIM.2021.25.403
Modified sinc: https://doi.org/10.1021/acsmeasuresciau.1c00054
