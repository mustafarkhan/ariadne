# Ariadne benchmark: 4 held-out tunnels per condition, 100 m in, link lost, return

Procedural tunnels (seeds from 2000), never used for training. Simulation only; sensor noise is assumed, see `ariadne/vo/data.py` (`MotionModel`) and `ariadne/bench/sim.py`.

| Condition | Configuration | Position error after 100 m, median / 95th pct (m) | Drift, % of distance (median) | Returned under the safety rule (std ≤ 3 m) | Return error if forced back, median / 95th pct (m) | Wall contacts on forced return | Spoofed GNSS fix rejected |
|---|---|---|---|---|---|---|---|
| lit | wheel+gyro | 3.99 / 5.25 | 4.0 % | 0/4 | 5.98 / 9.60 | 4/4 | 4/4 |
| lit | ariadne rgb only | 5.30 / 6.74 | 5.3 % | 0/4 | 6.23 / 14.66 | 4/4 | 4/4 |
| lit | ariadne rgb+depth+thermal | 16.32 / 20.34 | 16.3 % | 0/4 | 8.12 / 37.04 | 4/4 | 4/4 |
| dark | wheel+gyro | 3.99 / 5.25 | 4.0 % | 0/4 | 5.98 / 9.60 | 4/4 | 4/4 |
| dark | ariadne rgb only | 3.97 / 4.76 | 4.0 % | 0/4 | 6.11 / 8.41 | 4/4 | 4/4 |
| dark | ariadne rgb+depth+thermal | 9.99 / 13.42 | 10.0 % | 0/4 | 3.14 / 21.73 | 4/4 | 4/4 |
| smoke | wheel+gyro | 3.99 / 5.25 | 4.0 % | 0/4 | 5.98 / 9.60 | 4/4 | 4/4 |
| smoke | ariadne rgb only | 7.99 / 10.55 | 8.0 % | 0/4 | 5.26 / 10.08 | 4/4 | 4/4 |
| smoke | ariadne rgb+depth+thermal | 11.97 / 16.02 | 12.0 % | 0/4 | 7.41 / 11.38 | 4/4 | 4/4 |
