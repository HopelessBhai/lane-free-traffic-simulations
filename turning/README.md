# Mixed-traffic left turn

The Q&A slide shows a 60 s simulated left turn. Vehicles select a lateral path through the bend and steer toward it using a kinematic bicycle model with pure pursuit. Interactions and edge response affect the planned lateral offset. The approach brake accounts for the distance available to reach the turn speed. [Presentation video](../experiments/traffic_edge_in_response_tf0.3_60s.mp4)

| Source | Role |
|---|---|
| [traffic_edge_in_response.py](traffic_edge_in_response.py) | Reproduce the Q&A case, compute its summary and render the animation |
| [traffic_full.py](traffic_full.py) | Full fleet dynamics, interactions, path planning, steering and integration |
| [turn_band.py](turn_band.py), [turn_road.py](turn_road.py) | Turning band, road geometry and body clearances |
| [turning_audit.py](turning_audit.py) | Shared scenario settings and controlled audit cases |
| [animate.py](animate.py) | Vehicle geometry and MP4 rendering |

```sh
uv run --locked python reproduce.py run turning
```

The launcher uses seed 1, a 0.05 s step and 30% additional turners. It writes a CSV summary, PNG and MP4 with basename `traffic_edge_in_response_tf0.3_60s` under `results/turning/`. FFmpeg with libx264 is required. Horizontal is along the approach in the simulation view.

The reference run has 21 turners, of whom 15 finish within 60 s. Five new body-overlap events involve turners. To explore another setting from the repository root:

```sh
PYTHONPATH=. uv run --locked python turning/traffic_edge_in_response.py --seed 2 --turn-veh-frac 0.3 --out results/turning/seed2.png
```

Run the controlled turning regression suite with `uv run --locked python -m unittest discover -s turning/tests`.
