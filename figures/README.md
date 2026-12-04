# Figures from the final presentation

Run `uv run --locked python reproduce.py figures` from the repository root. Four plotting scripts draw the scientific figures from packaged data. FFmpeg extracts the Q&A still at 22 s in the presentation recording. Generated PNG files appear in `results/figures/`.

| Slides | Outputs |
|---|---|
| 1, 3, 4 | Athens tracks, class footprints, following geometry |
| 7–9 | Songdo exit paths, Songdo C empirical distributions, fitted car parameters |
| 10–13 | Speed and outflow, matched-seed changes, bike collision counts, fleet snapshot and platoon schematic |
| 16–18 | Full 90 s recovery and detail, lateral shift schematic, pair recovery |
| Q&A | Frame from the turning simulation |

After running all four studies, add `--from-runs` to read the numerical results and video from `results/`. The source PDF already contains the externally credited city and dataset photographs.
