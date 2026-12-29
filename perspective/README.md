# Code for the Perspective "Rheology after the viscometric era"

Each analysis script in `worked_example/` writes a JSON file of results. The figure scripts in `figures/` read only those files, so every figure regenerates in seconds:

```bash
cd figures
python make_paper_figures.py              # all eight figures
python make_paper_figures.py reach        # one figure
```

Messages from fontTools about font subsetting or timestamps are harmless.

To recompute a result from scratch, run its script from inside `worked_example/`, for example `python reach.py`. The fits in `family.py` and `reach.py` use eight processes and take the longest.

All reference fluids are homogeneous-flow models integrated with LSODA (`models.py`). We checked the solver against:
- the analytic Giesekus shear viscosity;
- N2/N1 = −α/2 at low Wi;
- Trouton ratios of 3 (uniaxial) and 4 (planar).

## Figures

| Fig. | Content | Figure function (`figures/`) | Results | Script (`worked_example/`) |
|---|---|---|---|---|
| 1 | Shear-to-planar reconstruction (King–McKinley test) | `make_paper_figures.fig_km` | `km_suite.json` | `km_suite.py` |
| 2 | Worked example: Giesekus fluid and fitted exponential PTT model | `make_paper_figures.fig_worked` | `results.json` | `fisher.py` |
| 3 | Stretch-reach schematic | `schematic_figs.fig_reach_schematic` | (schematic) | |
| 4 | Stretch reach against worst-case error | `results_figs.fig_reach` | `reach.json` | `reach.py` |
| 5 | Structural gain for the Giesekus fluid: admissible models in training and extension, and which added measurement removes which model | `schematic_figs.fig_gain_schematic` | `gain_curves.json`, `family_results.json`, `expshear_family_E3_S3.json`, `superposition_family.json` | `gain_curves.py` (evaluates the fits of `family.py`, `expshear_family.py`, `superposition_compare.py`) |
| 6 | Where rheometer data determine the response | `results_figs.fig_gainmap` | `gainmap.json`, `family_results.json` | `gainmap.py`, `family.py` |
| 7 | What each kind of data adds (stretch, flow type, stress component, deformation history) | `results_figs.fig_protocols` | `family_results.json`, `expshear_family_E1_E2.json`, `expshear_family_E3_S3.json`, `superposition_family.json`, `superposition_family_cons.json` | `family.py`, `expshear_family.py`, `superposition_compare.py` |
| 8 | Artifacts exam items | `make_paper_figures.fig_artifacts` | computed in the function | see also `../benchmark/artifacts.py` |
| 9 | Certifying learned constitutive models (fit to the polymer stress, solvent subtracted; the earlier fit to the total stress is kept in `certificate_total_stress.json`) | `make_paper_figures.fig_certificate` | `certificate.json` | `certificate.py` |

## Numbers in the text

| Result | Script | Output |
|---|---|---|
| Cramér–Rao bounds for the Giesekus parameters; the fitted exponential PTT model | `fisher.py` | `results.json` |
| Solvent-subtracted reconstruction, multimode and spectrum cases | `km_extensions.py`, `km_firstorder.py`, `km_multimode.py`, `km_test.py` | `km_extensions.json`, `km_firstorder.json` |
| Oldroyd 8-constant family, the UCM reach cap Wi_s = Wi/(2√(1+Wi²)), the UCM/LCM pair | `oldroyd8.py` | `oldroyd8.json` |
| Structural gain 𝒜 (Giesekus 𝒜 ≈ 16 at λε̇ = 100; 3–4 at λε̇ = 1 and 16–22 at λε̇ = 100 over three fluids) | `gain.py` | `gain.json` |
| Sensitivity of the reach trend (cutoff, per-fluid exponents, Spearman correlations) | `reach_sensitivity.py` | `reach_sensitivity.json` |
| Controls for the reach trend: Spearman correlations of the error with Wi_t, Wi_t/Wi_max, and the reach ratio ℛ; leave-one-fluid-out prediction; fixed-target correlations; hinge fit (breakpoint ℛ ≈ 0.7); training sets that reject every incorrect form | `reach_controls.py` | `reach_controls.json` |
| Stretch reach of the polystyrene solution of Nguyen *et al.* (2015) | `real_reach.py` | `real_reach.json` |
| Exponential shear (King *et al.*): stretch reach versus steady shear (UCM reach λα + 1/2; shear-thinning fluids match steady shear at the same peak rate), and the six-model family test with exponential-shear training sets E1–E3 and a steady-shear-to-Wi = 1000 control S3 (`python expshear_compare.py 0.15`) | `expshear_reach.py`, `expshear_family.py`, `expshear_compare.py` | `expshear_reach.json`, `expshear_family_E1_E2.json`, `expshear_family_E3_S3.json` |
| Parallel and orthogonal superposition: moduli by linearization about steady shear (`python superposition.py --check` verifies the low-frequency limits η and dσ/dγ̇), and the six-model family test with superposition training sets P1, O1, O2 at two scales of the signed logarithm (`python superposition_compare.py 0.15 [cons]`) | `superposition.py`, `superposition_compare.py` | `superposition_family.json`, `superposition_family_cons.json`, `superposition_skipped.json` |
| ePTT baseline: certificate passed, 9 % error in high-rate start-up, factor of 11 in uniaxial extension | `../benchmark/rheobench.py baseline` | `../benchmark/results/baseline_eptt.json` |

## Conventions

- **Admissible fit.** A candidate model is admissible if its root-mean-square logarithmic misfit to the training data is at most 0.15.
- **Worst-case error factor** (Figs. 4 and 6): the largest exp|ln(fit/reference)| over the admissible candidates. A perfect prediction scores 1.
- **Structural gain** (`gain.py`): the spread Δ of ln η_E over the admissible set, with the reference included, divided by the tolerance δ = 0.15. A divergent or sign-changing prediction makes 𝒜 unbounded.
- **Candidate classes.**
  - The six classes are Giesekus, exponential PTT, linear PTT, FENE-P, and Giesekus and exponential PTT with Gordon–Schowalter slip (non-affine deformation, not wall slip).
  - A class is never a candidate for a reference fluid from its own family.
  - For the FENE-P reference, the linear PTT class is also excluded. In steady homogeneous flow, linear PTT with ε = 1/b obeys the same equations as FENE-P. Fitted to the FENE-P fluid, it returns ε = 0.020 = 1/b with zero misfit and zero error in every steady flow. It is therefore the reference in disguise, not a competing model. It is excluded from the worst-case error of Figs. 4 and 6. The structural gain keeps it in the admissible set, where it coincides with the reference and leaves Δ unchanged.
  - The exclusion does not change Fig. 6, because a candidate with zero error never sets the worst case. It matters only for which training sets appear in Fig. 4b: with uniaxial training data up to λε̇ = 10 or 30, no other class fits the FENE-P fluid within the cutoff.
