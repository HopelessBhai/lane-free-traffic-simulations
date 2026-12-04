# Finite-platoon stability

Slides 14–18 use a prescribed 5 m/s leader, active road edges and externally fixed lateral positions. The reacting follower’s lateral projection overlaps its leader, its bumper gap exceeds 2 m, and the acceleration limits stay inactive. The runner compares the full nonlinear longitudinal force with its local linearization. [Experiment and checks](run.py)

```sh
uv run --locked python reproduce.py run platoon --smoke
uv run --locked python reproduce.py run platoon
```

The short check verifies the equilibrium and Jacobian and steps through the disturbance. The full experiment uses RK4 with a 0.04 s step for 90 s. At 10 s the first follower receives a +0.10 m gap and +0.05 m/s speed perturbation. The held-displacement case adds a 0.02 m shift toward the nearer edge. The pair, five-follower and control cases share the same force functions.

Outputs in `results/platoon/` include trajectories, a CSV summary, numerical checks in `validation.json`, and the plotted pair response as PNG and MP4. The slide figure command reads the trajectories to draw the five-follower full-run/detail panels and the two-position pair comparison.

The equilibrium bumper gap is 13.794209 m. The temporal roots have real part −0.422691 per second. The final displacement-induced spacing change is 0.030509 m against the 0.029998 m linear prediction. These are temporal recovery tests for finite platoons.
