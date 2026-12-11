# Reference data for the presentation

| Directory | Contents |
|---|---|
| `corridors/` | Six-case metric and parameter tables, decimated Athens tracks, projected Songdo C paths and sampled empirical cumulative distribution curves. Full-sample KS statistics accompany the curves. See the [raw-data manifest and credits](../corridors/README.md). |
| `sensitivity/` | Five archived metric tables plus the positions and classes plotted at 90 s in the demand-1.2, seed-1 baseline. |
| `platoon/` | Nonlinear and linear trajectories, validation report and case summary from the noise-free study. |
| `turning/` | Summary of the approved 60 s run. The matching MP4 is in [experiments](../experiments/traffic_edge_in_response_tf0.3_60s.mp4). The PDF links to the presentation’s Google Drive copy. |

`reproduce.py figures` reads these files. Study reruns write separate results under the repository’s `results/` directory.
