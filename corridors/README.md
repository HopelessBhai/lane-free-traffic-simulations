# Fitting and replaying six observed corridors

Slides 7–11 use three Athens midblocks (cars and motorcycles) and three Songdo exit legs (cars and heavy vehicles). Each case uses its published 180 s window, estimates class parameters from that window, then replays its observed arrivals with seed 42. The speed and gap comparisons measure in-sample fit.

## Raw data

Download the three Athens CSVs and place them under the local names below. Data source: pNEUMA – open-traffic.epfl.ch. Cite Barmpounakis and Geroliminis, *On the new era of urban traffic monitoring with massive drone data*, and the dataset. [EPFL download page](https://open-traffic.epfl.ch/index.php/downloads/) · [Dataset record](https://zenodo.org/records/10491409) · [Paper](https://doi.org/10.1016/j.trc.2019.11.023)

| Published filename | Local path |
|---|---|
| 20181024_d1_0830_0900.csv | datasets/pNeuma_1.csv |
| 20181024_d6_0900_0930.csv | datasets/pNeuma_2.csv |
| 20181030_d6_0830_0900.csv | datasets/pNeuma_3.csv |

Download the three Songdo archives `2022-10-04_A.zip`, `2022-10-04_B.zip`, and `2022-10-04_C.zip`. Extract each into its own matching folder under `datasets/Songdo/`, for example `datasets/Songdo/2022-10-04_C/2022-10-04_C_AM2.csv`. The default replay reads the published session. Repeating window selection uses all ten CSVs per site. Credit Robert Fonod, Haechan Cho, Hwasoo Yeo and Nikolas Geroliminis. [Songdo Traffic data](https://zenodo.org/records/17924857) · [Paper](https://doi.org/10.1016/j.trc.2025.105205)

To verify the downloaded bytes on Linux, run `(cd datasets && sha256sum -c ../corridors/input-sha256.txt)`. The figures-only command uses derived plot data and needs no raw files.

## Run

```sh
uv run --locked python reproduce.py run corridors --data datasets --case songdo_C
uv run --locked python reproduce.py run corridors --data datasets
```

The default replay uses the published geometry and time limits in [windows.json](windows.json) and refits parameters from raw tracks. Add `--reselect` to repeat the original spatial and temporal search. Use `--data` for an alternative data root. Case names are `pneuma_1` through `pneuma_3` and `songdo_A` through `songdo_C`. The launcher selects the historical IAM. [Athens driver](compare_pneuma.py) · [Songdo driver](compare_songdo.py) · [Metrics](metrics.py)

Each case writes selected geometry, fitted parameters, diagnostics, trajectory recording, plots and metric tables to `results/corridors/<case>/`. The full run also writes the cross-site parameter comparison and prepares the plot inputs for slides 1 and 8–11. The descriptive gap metric uses longitudinal centre-to-centre distances. Fitting uses positive same-lane bumper gaps and class-specific length estimates.

| Window | Speed KS | Centre-gap KS |
|---|---:|---:|
| Athens 1 | 0.231 | 0.065 |
| Athens 2 | 0.239 | 0.045 |
| Athens 3 | 0.174 | 0.091 |
| Songdo A | 0.412 | 0.086 |
| Songdo B | 0.246 | 0.093 |
| Songdo C | 0.236 | 0.070 |

The runner checks each case against its archived KS values. Slide 9 uses car desired-speed estimates of 8.23–8.88 m/s in Athens and 9.83–14.23 m/s in Songdo. The mean fitted minimum bumper gaps across the three corridors are 1.10 m and 2.03 m, respectively. Slide 11 pairs observed and replayed mean car speed with all-class longitudinal spacing from each case’s metrics table.

The derived Athens paths preserve the pNEUMA data terms. The Songdo paths and observed distributions derive from the Fonod et al. data under CC BY 4.0. The slide views subsample, project or aggregate the observed tracks. [pNEUMA data terms](https://zenodo.org/records/10491409) · [Songdo data terms](https://zenodo.org/records/17924857)
