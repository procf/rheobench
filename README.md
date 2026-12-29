# RheoBench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25771530.svg)](https://doi.org/10.5281/zenodo.25771530)

A runnable benchmark for learned constitutive models of complex fluids, and the code for every figure of the Perspective

> S. Jamali, "Rheology after the viscometric era," *J. Rheol.* (submitted, 2026).

RheoBench v0.3, the version used in the submitted Perspective, is archived at Zenodo, [doi:10.5281/zenodo.25771530](https://doi.org/10.5281/zenodo.25771530). [doi:10.5281/zenodo.24995029](https://doi.org/10.5281/zenodo.24995029) always resolves to the latest version.

This is version 0. It is deliberately small. Its purpose is to fix the interface, the reporting format, and the physical pass criteria, so that others can add fluids, flows, and experimental data to a common structure.

## Repository layout

```
benchmark/                      RheoBench v0
  rheobench.py                  data generation, scoring, and the certificate tests
  artifacts.py                  the artifacts exam (inertia, wall slip, edge fracture, clean controls)
  models.py                     homogeneous-flow solvers for the reference fluids
  data/
    giesekus_1mode/  fenep_1mode/  eptt_1mode/  giesekus_2mode/
                                reference fluids with known answers: training and held-out protocols,
                                clean and noisy (2 %) versions, and meta.json (model, parameters, stretch reach)
    artifacts/                  18 shuffled items (items.json) and their answers (labels.json)
    experimental/               four published data sets (data and metadata, not yet scored)
  results/baseline_eptt.json    the exponential PTT baseline
perspective/                    code for every figure and number in the Perspective
  worked_example/               analysis scripts and their saved results (*.json)
  figures/                      figure scripts and the final PDFs (Figs. 1-8)
```

## Quick start

Python 3.9 or later.

```bash
pip install -r requirements.txt
cd benchmark
python rheobench.py baseline        # score the ePTT baseline on the Giesekus fluid -> results/
python rheobench.py generate        # regenerate data/ from the reference models
python artifacts.py                 # regenerate the artifacts exam
cd ../perspective/figures
python make_paper_figures.py        # regenerate Figs. 1-8 from the saved results
```

## Scoring your own model

A model is a function `stress(L_of_t, t_eval)`, or an object with a `.stress(L_of_t, t_eval)` method, that returns the total stress tensor (n_t × 3 × 3) for a homogeneous flow with velocity-gradient history `L(t)`, starting from rest. Closed-form models, learned operators, and simulation surrogates are scored in the same way. Train only on the tier-0 files, then:

```bash
cd benchmark
python rheobench.py score examples/submission_example.py:model --fluid all
```

[benchmark/examples/submission_example.py](benchmark/examples/submission_example.py) is a working template. See [benchmark/README.md](benchmark/README.md) for the conventions, the file formats, and the reporting rules.

Every entry reports:
- the training and held-out protocols;
- the stretch reach of its training data, Wi_s = λ max{(γ̇/2) sin 2χ_p, ε̇}, where χ_p is the orientation of the polymer stress after the solvent is subtracted;
- held-out errors (relative L2, worst-case factor, and the number of sign errors);
- the certificate items it passes;
- its artifacts-exam score.

## Reproducing the Perspective

[perspective/README.md](perspective/README.md) maps each figure and each number in the text to the script and the saved result it comes from. Results are saved as JSON, so the figures regenerate in seconds. Re-running the model fits (`family.py`, `reach.py`) takes considerably longer.

## Licenses

- Code: MIT ([LICENSE](LICENSE)).
- Synthetic data, the artifacts exam, and saved results: CC BY 4.0.
- Experimental entries: these remain under their original terms; see [DATA_LICENSE.md](DATA_LICENSE.md). Cite the original papers and data sets whenever you use them.

## Citation

If you use RheoBench, cite the Perspective (see [CITATION.cff](CITATION.cff)) and the original source of every experimental data set you use.

## Contributing

We especially welcome:
- experimental entries with raw waveforms and full metadata;
- thixotropic and aging fluids for tier 1;
- resolved complex flows for tiers 3 and 4.

Open an issue that describes the data and its license before you submit a pull request.
