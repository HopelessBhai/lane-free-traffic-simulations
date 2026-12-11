# Archived straight-road IAM

The presentation’s corridor replays and sensitivity sweeps use the October model. The archived sensitivity source supplies the historical road, fleet, parameter, ACC, MTM and NumPy force modules. Shared support files provide vehicle types, recording and scenario setup. A separate interpreter loads this package for both studies. The platoon and turning launchers load the main IAM package. This preserves the force timing used in each set of published numbers.

The Python port derives from Martin Treiber’s JavaScript mixed-traffic simulator. The upstream checkout identifies commit `037b929383b81448e03f897ff76adcb4437b2b56` and distributes the GNU GPL v3 license. The original license text is included for the upstream implementation. [Original code](https://github.com/MTGermany/mixedTraffic) · [Upstream license](UPSTREAM-LICENSE) · [Model paper](https://doi.org/10.1016/j.physa.2018.05.086)
