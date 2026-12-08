# RheoBench v0

A small, runnable benchmark for learned constitutive models of complex fluids, released with the Perspective "Rheology after the viscometric era" (J. Rheol., submitted). Version 0 is deliberately modest. It fixes the interface, the reporting format, and the physical criteria, so that the community can add fluids, flows, and experimental data to a common structure.

## What a model must provide

One function: `stress(L_of_t, t_eval)`. It returns the total stress (n_t × 3 × 3) for a homogeneous flow with velocity-gradient tensor L(t), starting from rest. Closed-form models, learned operators, and simulation surrogates are scored the same way.

## Contents

| Tier | v0 content | Data |
|---|---|---|
| 0, material point (training) | SAOS (in `meta`), steady shear 0.01 ≤ λγ̇ ≤ 100 (σ12, N1, N2), start-up shear at λγ̇ = 1, 10, 30, LAOS at γ0 = 0.1, 1, 3 | `data/<fluid>/{steady_shear,startup_shear,laos}.json` |
| 2, flow type (held out) | steady uniaxial and planar extension 0.1 ≤ λε̇ ≤ 100, start-up uniaxial at λε̇ = 1, 10, start-up shear at λγ̇ = 100 | `data/<fluid>/{steady_uniaxial,steady_planar,startup_uniaxial,startup_shear_high}.json` |
| artifacts exam | 18 shuffled items: SAOS with instrument inertia, steady stress sweeps with wall slip, rate sweeps with edge fracture, and clean controls | `data/artifacts/items.json`, labels in `labels.json` |

Reference fluids (known answers; all with a Newtonian solvent, η_s = 0.1 Pa s, η_0 = 1 Pa s): single-mode Giesekus, single-mode FENE-P, single-mode exponential PTT, and a two-mode Giesekus fluid. Every file has a `clean` and a `noisy` (2 % relative noise) version. `meta.json` records the model and parameters, and the stretch reach of the training data.

## Experimental entries (v0)

| Entry | Content | Source and licence |
|---|---|---|
| `experimental/corman2019_putties` | creep (100, 1000, 10000 Pa), SAOS modulus, compliance and viscosity, stress sweeps at 0.1 and 100 rad/s, and stress relaxation of six silicone therapy putties; mean and standard deviation over three repeats | Corman and Ewoldt, Appl. Rheol. 29, 141 (2019); data Marsh, Corman, Ramlawi, Sen, Ewoldt, Materials Data Facility, doi:10.18126/ff0v-7304 (no licence is stated on the record, so the files are not redistributed here: download them from the DOI into this folder, see its README) |
| `experimental/nguyen2015_PS_DEP` | SAOS; steady uniaxial and planar extensional viscosity of a 3.9M polystyrene solution in diethyl phthalate (21.5 C) | digitized from Figs. 1 and 5(b) of Nguyen, Bhattacharjee and Sridhar, J. Rheol. 59, 821 (2015); uncertainty about 2 % (SAOS) and 10 % (extension), larger where markers overlap (15 < De < 60) |
| `experimental/armstrong2016_fumed_silica` | steady shear, step up/down, SAOS, LAOS, UD-LAOS of a 2.9 vol% fumed silica suspension | Armstrong, Beris, Rogers, Wagner, J. Rheol. 60, 433 (2016); data doi:10.17632/nfknmxdxd2.1, CC BY 4.0 |
| `experimental/donley2020_carbopol` | amplitude sweeps and decomposed LAOS waveforms of Carbopol 980 | Donley, Singh, Shetty, Rogers, PNAS 117, 21945 (2020); data doi:10.17632/y9m8ptydgw.1, CC BY 4.0 (raw files not redistributed) |

The putty entry is the only one with replicate statistics, so it also provides a measured noise model for tier 0.

## What is reported

Every entry reports all of the following, not just the relative L2 error:
- **Training and held-out protocols used.** Held-out data must never be used for training or model selection.
- **Stretch reach of the training data**, Wi_s = λ max (γ̇/2) sin 2χ_p, with χ_p the orientation of the polymer stress (solvent subtracted), compared with the stretch rates of the targets.
- **Errors on held-out targets.** Relative L2, worst factor, and number of sign errors.
- **Certificate.** Non-negative dissipation, monotonic flow curve, bounded start-up shear and extension at high rate, and frame invariance (a rotated flow must give a rotated stress).
- **Artifacts exam.** Accuracy, and the number of artifacts read as physics.

## Usage

```
python rheobench.py generate      # (re)create data/
python rheobench.py baseline      # score the ePTT baseline on the Giesekus fluid -> results/
python artifacts.py               # (re)create the artifacts exam
```

Baseline (exponential PTT fitted to the Giesekus fluid's SAOS and steady shear): it passes every certificate item, and its relative L2 error in high-rate start-up shear is 9 %. It misses steady uniaxial extension by a factor of 11. This is the gap the benchmark is designed to expose.

## Next versions

- Tier 1 (memory): thixotropic and aging fluids, with held-out ages and rest times.
- Tiers 3–4: resolved complex flows (contraction, cylinder, cross-slot, elasto-inertial channel) with physical metrics (vortex size, shedding frequency, attractor statistics).
- Experimental entries from several laboratories, with raw waveforms and metadata.
- A cost-at-equal-accuracy comparison against a named, well-tuned solver.
