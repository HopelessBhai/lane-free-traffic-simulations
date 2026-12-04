# Straight-road Intelligent Agent Model

The road stores each vehicle’s longitudinal position, lateral position and two velocity components. Cars, trucks and motorcycles have separate dimensions, speed targets, time headways and acceleration parameters. Positions and bumper gaps are in metres, speed is in m/s, and acceleration is in m/s².

- [config.py](core/config.py) defines vehicle parameters and the lane-free baseline.
- [road.py](core/road.py) selects interactions, assembles longitudinal and lateral acceleration, advances the fleet and handles arrivals.
- [numpy_forces.py](models/numpy_forces.py) implements free acceleration, leader interaction, lateral response and boundary forces. Slide 5 shows how these terms enter the model.
- [scenario.py](scenario.py) and [recording.py](recording.py) construct and record a straight-road run.

From the repository root, run a five-second fixed-seed example:

```sh
uv run --locked python -m iam.example
```

The example prints the frame count and final active vehicle count. The separate [historical model](../historical/README.md) supplies the straight-road dynamics used in the corridor fitting and sensitivity studies.
