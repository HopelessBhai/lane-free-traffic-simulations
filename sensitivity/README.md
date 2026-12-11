# Fleet sensitivity

Slides 12–15 use one-at-a-time changes to car and bike desired speed (`v0`), car time headway (`T`), car minimum gap (`s0`), car and bike acceleration (`a`), and bike comfortable deceleration (`b`). The sweep uses the October IAM snapshot. [Study preset](run.py) · [Simulation and metric definitions](v0_sweep.py)

## Run

```sh
uv run --locked python reproduce.py run sensitivity --one
uv run --locked python reproduce.py run sensitivity --parameter s0 --workers 4
uv run --locked python reproduce.py run sensitivity --workers 4
```

The first command reproduces the full 180 s high-demand baseline at seed 1. The second runs all presented cases for one parameter. The third runs all 366 cases. Adjust worker count to available CPU and disk capacity. Each case saves a CSV, NPZ trajectory and JSON settings in `results/sensitivity/<parameter>/runs/`. The complete parameter tables are saved to `results/sensitivity/<parameter>.csv`. Generated numeric metrics are checked against the archived values.

| Setting | Value |
|---|---|
| Parameter levels | −20% to +20% in 5% steps |
| Requested inflows | 0.3 and 1.2 vehicles/s |
| Seeds | 1, 2, 3, paired across settings |
| Geometry | 200 m × 9.3 m, measurement section 30–170 m |
| Timing | 0.05 s step, 180 s simulation, first 60 s warmup |
| Requested fleet shares | 50% car, 10% truck, 40% motorcycle |

Slide 12 plots the mean and sample SD across seeds. Slide 13 first calculates each seed’s percentage change relative to its baseline, then averages. Slide 14 sums new body-overlap onsets for all vehicle pairs. One sustained overlap counts once. At higher demand, bike braking gives zero onsets at +15% and two at +20%. Slide 15 repeats the event count for car time headway and minimum gap. Slide 18 uses the 90 s snapshot from the higher-demand baseline at seed 1.
