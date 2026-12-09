# RheoBench v0

A small, runnable benchmark for learned constitutive models of complex fluids, released with the Perspective "Rheology after the viscometric era" (J. Rheol., submitted). Version 0 is deliberately modest. It fixes the interface, the reporting format, and the physical criteria, so that the community can add fluids, flows, and experimental data to a common structure.

## What a model must provide

A function `stress(L_of_t, t_eval)`, or an object with a `.stress(L_of_t, t_eval)` method. It returns the total stress (n_t × 3 × 3) for a homogeneous flow with velocity-gradient tensor L(t), starting from rest. An object may also set `eta_s` (Pa s), the solvent viscosity that is subtracted when the stretch reach is computed from its predicted stress. Closed-form models, learned operators, and simulation surrogates are scored the same way. [`examples/submission_example.py`](examples/submission_example.py) has two working submissions, a Newtonian function and an Oldroyd-B class.

Conventions:
- `L_of_t(t)` returns the 3 × 3 tensor L_ij = ∂v_i/∂x_j. Simple shear at rate γ̇ is `L[0, 1] = γ̇`; uniaxial extension at rate ε̇ is diag(ε̇, −ε̇/2, −ε̇/2); planar extension is diag(ε̇, −ε̇, 0).
- The returned stress is the total extra stress (polymer plus solvent) with the isotropic pressure dropped. N1 = σ11 − σ22, N2 = σ22 − σ33.
- Units are Pa, s, and Pa s.

## Scoring a model

```
python rheobench.py score examples/submission_example.py:model                 # one fluid (Giesekus by default)
python rheobench.py score my_model.py:my_model --fluid all --out report.json    # all four reference fluids
python artifacts.py score answers.json                                          # the artifacts exam
```

The model is given as `file.py:name` (or `module:name`). The report contains the training and held-out protocols, the stretch reach of the training data and the reach ratio of each extensional target, the certificate, the errors on the training data (`training_fit`), and the errors on the held-out targets (`scores`). Report the training fit alongside the held-out scores: a Newtonian fluid, which fits none of the training data, still predicts steady extension of the Giesekus fluid to within a factor of 2. A prediction that blows up or is not finite is reported as `"diverged": true` with null errors.

The artifacts-exam answer file is a JSON dict `{item_id: label}` with labels `clean`, `inertia`, `slip`, or `edge_fracture`.

## File formats

Each file in `data/<fluid>/` is one protocol:

```
{"group": "train" | "target", "protocol": "steady_shear", "spec": {...}, "clean": [row, ...], "noisy": [row, ...]}
```

`spec` gives the rates (or amplitudes) and times. Each row is one rate or amplitude:

| Protocol | Row keys |
|---|---|
| `steady_shear`, `startup_shear`, `startup_shear_high` | `rate` (γ̇, 1/s), `t` (s), `s12`, `N1`, `N2` (Pa); steady files hold the value at t = 60 s |
| `laos` | `amp` (γ0), `t`, `gdot` (γ̇(t) = γ0 ω cos ωt, ω = 1 rad/s), `s12`, `N1` |
| `steady_uniaxial`, `startup_uniaxial` | `rate` (ε̇), `t`, `etaE` = (σ11 − σ22)/ε̇ (Pa s) |
| `steady_planar` | `rate`, `t`, `etaP1` = (σ11 − σ22)/ε̇ |

`noisy` has 2 % relative Gaussian noise on every stress (seed 0). `meta.json` holds the reference model, its exact parameters, and the stretch reach of the training data. It is the answer key: a submission must not read `meta.json`, the held-out files, or `data/artifacts/labels.json`. v0 is scored on trust; a later version will hold the answers back.

## Contents

| Tier | v0 content | Data |
|---|---|---|
| 0, material point (training) | linear viscoelasticity from LAOS at γ0 = 0.1 (no separate SAOS file), steady shear 0.01 ≤ λγ̇ ≤ 100 (σ12, N1, N2), start-up shear at λγ̇ = 1, 10, 30, LAOS at γ0 = 0.1, 1, 3 | `data/<fluid>/{steady_shear,startup_shear,laos}.json` |
| 2, flow type (held out) | steady uniaxial and planar extension 0.1 ≤ λε̇ ≤ 100, start-up uniaxial at λε̇ = 1, 10, start-up shear at λγ̇ = 100 | `data/<fluid>/{steady_uniaxial,steady_planar,startup_uniaxial,startup_shear_high}.json` |
| artifacts exam | 18 shuffled items: SAOS with instrument inertia, steady stress sweeps with wall slip, rate sweeps with edge fracture, and clean controls | `data/artifacts/items.json` (answers in `labels.json`) |

Reference fluids (known answers; all with a Newtonian solvent, η_s = 0.1 Pa s, η_0 = 1 Pa s): single-mode Giesekus, single-mode FENE-P, single-mode exponential PTT, and a two-mode Giesekus fluid. Every file has a `clean` and a `noisy` (2 % relative noise) version. `meta.json` records the model and parameters (the answer key) and the stretch reach of the training data.

## Experimental entries (v0)

| Entry | Content | Source and license |
|---|---|---|
| `experimental/corman2019_putties` | creep (100, 1000, 10000 Pa), SAOS modulus, compliance and viscosity, stress sweeps at 0.1 and 100 rad/s, and stress relaxation of six silicone therapy putties; mean and standard deviation over three repeats | Corman and Ewoldt, Appl. Rheol. 29, 141 (2019); data Marsh, Corman, Ramlawi, Sen, Ewoldt, Materials Data Facility, doi:10.18126/ff0v-7304 (no license is stated on the record, so the files are not redistributed here: download them from the DOI into this folder, see its README) |
| `experimental/nguyen2015_PS_DEP` | SAOS; steady uniaxial and planar extensional viscosity of a 3.9M polystyrene solution in diethyl phthalate (21.5 C) | digitized from Figs. 1 and 5(b) of Nguyen, Bhattacharjee and Sridhar, J. Rheol. 59, 821 (2015); uncertainty about 2 % (SAOS) and 10 % (extension), larger where markers overlap (15 < De < 60) |
| `experimental/armstrong2016_fumed_silica` | steady shear, step up/down, SAOS, LAOS, UD-LAOS of a 2.9 vol% fumed silica suspension | Armstrong, Beris, Rogers, Wagner, J. Rheol. 60, 433 (2016); data doi:10.17632/nfknmxdxd2.1, CC BY 4.0 |
| `experimental/donley2020_carbopol` | amplitude sweeps and decomposed LAOS waveforms of Carbopol 980 | Donley, Singh, Shetty, Rogers, PNAS 117, 21945 (2020); data doi:10.17632/y9m8ptydgw.1, CC BY 4.0 (raw files not redistributed) |

The putty entry is the only one with replicate statistics, so it also provides a measured noise model for tier 0.

## What is reported

Every entry reports all of the following, not just the relative L2 error:
- **Training and held-out protocols used.** Held-out data must never be used for training or model selection.
- **Stretch reach of the training data**, Wi_s = λ max{(γ̇/2) sin 2χ_p, ε̇}, with χ_p the orientation of the polymer stress (solvent subtracted), compared with the stretch rates of the targets.
- **Errors on held-out targets.** Relative L2, worst factor, and number of sign errors.
- **Certificate.** Non-negative dissipation, monotonic flow curve, bounded start-up shear and extension at high rate, and frame invariance (a rotated flow must give a rotated stress).
- **Artifacts exam.** Accuracy, and the number of artifacts read as physics.

## Usage

```
python rheobench.py generate      # (re)create data/
python rheobench.py baseline      # score the ePTT baseline on the Giesekus fluid -> results/
python rheobench.py score FILE.py:NAME [--fluid NAME|all] [--out report.json]
python artifacts.py               # (re)create the artifacts exam
python artifacts.py score answers.json
```

Baseline (exponential PTT fitted to the Giesekus fluid's SAOS and steady shear): it passes every certificate item, and its relative L2 error in high-rate start-up shear is 9 %. It misses steady uniaxial extension by a factor of 11. This is the gap the benchmark is designed to expose.

## Next versions

- Tier 1 (memory): thixotropic and aging fluids, with held-out ages and rest times.
- Tiers 3–4: resolved complex flows (contraction, cylinder, cross-slot, elasto-inertial channel) with physical metrics (vortex size, shedding frequency, attractor statistics).
- Experimental entries from several laboratories, with raw waveforms and metadata.
- A cost-at-equal-accuracy comparison against a named, well-tuned solver.
