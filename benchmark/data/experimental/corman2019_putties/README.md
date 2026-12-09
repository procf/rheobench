# Silicone therapy putties (Corman and Ewoldt 2019)

Six commercial silicone putties (extra-soft to extra-firm). The data are creep at 100, 1000 and 10000 Pa, SAOS (modulus, compliance and viscosity), stress sweeps at 0.1 and 100 rad/s, and stress relaxation. Values are the mean and standard deviation over three repeats, so this is the one RheoBench entry with a measured noise model.

The data set has no license on its record, so RheoBench does not redistribute the files. To use the entry:

1. Open https://doi.org/10.18126/ff0v-7304 (Materials Data Facility) and download the files through Globus (a free Globus login is needed).
2. Place these eleven spreadsheets in this folder:
   `01_Creep_100Pa.xlsx`, `02_Creep_1000Pa.xlsx`, `03_Creep_10000Pa.xlsx`, `04_SAOS_Compliance.xlsx`, `05_SAOS_Modulus.xlsx`, `06_SAOS_Viscosity.xlsx`, `07_Stress_Sweep_0p1_radps.xlsx`, `08_Stress_Sweep_100_radps.xlsx`, `09_Stress_Relaxation_1pct.xlsx`, `10_Stress_Relaxation_extra_firm_25C.xlsx`, `11_Stress_Relaxation_extra_firm_75C.xlsx`.

No v0 script reads these files yet; the entry is provided as data for future scoring (`openpyxl`, in `requirements.txt`, reads them).

When you use these data, cite:

- R. E. Corman and R. H. Ewoldt, "Mapping linear viscoelasticity for design and tactile intuition," *Appl. Rheol.* **29**, 141–161 (2019), doi:10.1515/arh-2019-0013.
- M. C. Marsh, R. E. Corman, N. Ramlawi, S. Sen, and R. H. Ewoldt, "Linear viscoelastic measurements of commercial therapy putties for design and intuition," Materials Data Facility (2026), doi:10.18126/ff0v-7304.
