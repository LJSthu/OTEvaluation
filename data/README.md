# California ACS Income sample

The input is derived from the U.S. Census Bureau's [2018 American Community Survey, one-year Public Use Microdata Sample](https://www.census.gov/programs-surveys/acs/microdata/access/2018.html). The California person file was obtained from the [ACSIncome mirror](https://huggingface.co/datasets/davidboetius/ACSIncome-2018-1-Year/blob/main/psam_p06.csv).

The preparation follows the income task in [WhyShift 0.1.3](https://pypi.org/project/whyshift/0.1.3/). The first 4,000 rows in the original order remain after applying the following procedure.

1. Keep records with AGEP > 16, PINCP > 100, WKHP > 0 and PWGTP ≥ 1. The label is one when PINCP exceeds $50,000.
2. Encode the features in the WhyShift income order. Fit the standardization of columns 3–76 on all 195,665 eligible rows. Leave sex and age in the original units.
3. Take the first 4,000 eligible rows. Save the 4,000 × 76 float64 matrix as `x` and the integer labels as `y` in `ca2018.npz`. Add 10⁻¹⁰ at runtime to mirror the historical experiments.

The first and second blocks of 2,000 rows contain 81 and 86 positives, respectively. Both contributed to standardization. Only the first contributed to classifier fitting. This ordered, unweighted sample supports the numerical reproduction. It does not estimate population performance. The simulations let encoded features move continuously.

The runner reads the bundled arrays directly. It does not download the source CSV.

| File | SHA-256 |
|---|---|
| psam_p06.csv | `dc2187fc90df2c5f6b546ee89a2b41c9a97379c9e7136461b6a6c8de871b43e0` |
| ca2018.npz | `4c4b1c712062e69d3ee749b89de9bed17111b720425b979fedd2cd091d2a1056` |
