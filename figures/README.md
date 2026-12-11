# Figures from the final presentation

Run `uv run --locked python reproduce.py figures` from the repository root. The plotting scripts draw the scientific figures from packaged data. FFmpeg extracts the Q&A still at 22 s in the presentation recording. Generated PNG files appear in `results/figures/`.

| Slides | Outputs |
|---|---|
| 1, 4, 5 | Athens tracks, class footprints, following geometry |
| 8–11 | Songdo exit paths, fitted car desired speed and minimum bumper gap, Songdo C empirical distributions, six-corridor speed and spacing comparison |
| 12–15 | Speed and outflow, matched-seed changes, bike and car overlap counts |
| 18 | Fleet snapshot and platoon schematic |
| 21–23 | Full 90 s recovery and detail, lateral shift schematic, pair recovery |
| Q&A | Frame from the turning simulation |

After running all four studies, add `--from-runs` to read the numerical results and video from `results/`. The source PDF already contains the externally credited city and dataset photographs.
