# Vehicle interactions in lane-free traffic

**Atmadip Goswami · CE 299 · University of California, Berkeley · Fall 2026**

How well does the Intelligent Agent Model (IAM) reproduce observed vehicle spacing? How do driver parameters affect a mixed stream, and how does a follower recover from a disturbance? This repository accompanies the December 8 edition of the talk (24 main slides and a left-turn Q&A). [Presentation PDF](ppts/finals/11_29.pdf) · [Turning video](experiments/traffic_edge_in_response_tf0.3_60s.mp4)

## Redraw the presentation figures

Install uv and FFmpeg (with the libx264 encoder). From the repository root, run:

```sh
uv sync --locked
uv run --locked python reproduce.py figures
```

The command draws the 16 model diagrams, trajectory views and result figures in `results/figures/` from the included measurements and recordings. It works without downloading the raw trajectory datasets. The original photographs and their credits are in the PDF. Python 3.12 and the numerical and plotting dependencies are specified in the project environment. [Figure guide](figures/README.md)

## Rerun the studies

| Slides | Module | Command from the repository root |
|---|---|---|
| 4–6 | [IAM model](iam/README.md) | `uv run --locked python -m iam.example` |
| 1, 7–11 | [Corridor fitting and replay](corridors/README.md) | `uv run --locked python reproduce.py run corridors --data datasets` |
| 12–15, 18 | [Fleet sensitivity](sensitivity/README.md) | `uv run --locked python reproduce.py run sensitivity --workers 4` |
| 16–24 | [Platoon stability](platoon/README.md) | `uv run --locked python reproduce.py run platoon` |
| Q&A | [Turning simulator](turning/README.md) | `uv run --locked python reproduce.py run turning` |

For a quick numerical check, run `uv run --locked python reproduce.py run platoon --smoke`. For one complete 180 s fleet simulation, use `uv run --locked python reproduce.py run sensitivity --one`. A full corridor replay requires the raw files identified in the corridor guide. The full sensitivity preset runs 366 cases.

The study commands write to `results/<study>/`. After completing all four, use `uv run --locked python reproduce.py figures --from-runs` to plot the regenerated results. The default figure command reads the packaged [reference results](reference/README.md).

## Results to check

- **Observed traffic.** Each of the six in-sample corridor replays has a smaller KS distance for longitudinal centre gaps than for speeds. For Songdo C the distances are 0.0704 and 0.2363.
- **Sensitivity.** The car time-headway and minimum-gap sweeps both have three overlap onsets at baseline. Only the minimum-gap sweep reaches zero at both +15% and +20%. At demand 1.2 vehicles/s, increasing car acceleration by 5% changes mean outflow by −8.11% and stream speed by −0.08%, relative to each seed’s baseline. Raising bike acceleration gives 14 overlap onsets pooled across settings above baseline, compared with five below.
- **Stability.** At 5 m/s, the equilibrium bumper gap is 13.7942 m. All five followers recover speed after the first follower is disturbed. Holding one follower 2 cm nearer the edge increases its final gap by 3.05 cm. The linear prediction is 3.00 cm.
- **Turning.** In the 60 s mixed-traffic case, 15 of 21 turners finish. Five body-overlap events involve turners.

## Sources

The Python simulator follows Martin Treiber’s mixed-traffic implementation. The corridor and fleet experiments use the archived October dynamics, while the platoon and turning experiments use the model and extensions accompanying the final presentation. The study launcher selects the appropriate implementation. [Model source and license](historical/README.md) · [Dataset sources and credits](corridors/README.md)
