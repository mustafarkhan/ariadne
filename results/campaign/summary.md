# Ariadne test campaign: 4000 runs, 4000 distinct procedural tunnels

Simulation only. Wheels + calibrated gyro + gated fixes (camera odometry off, as shipped). Return with a corridor-following local planner. 'Home' = stopped within 3 m of the entry.

## 1. Drift and return by environment and mission length (no faults)

| Environment | 25 m: drift med / p95 (%) | 50 m: drift med / p95 (%) | 100 m: drift med / p95 (%) | 200 m: drift med / p95 (%) | 25 m: home | 50 m: home | 100 m: home | 200 m: home |
|---|---|---|---|---|---|---|---|---|
| service_tunnel | 3.2 / 6.3 | 3.6 / 7.8 | 4.0 / 10.1 | 5.7 / 16.7 | 49/50 | 40/50 | 24/50 | 5/50 |
| mine_collapse | 3.3 / 6.8 | 7.6 / 11.9 | 4.2 / 14.0 | 5.9 / 16.9 | 19/50 | 17/50 | 20/50 | 10/50 |
| sewer_pipe | 3.3 / 7.1 | 4.8 / 8.5 | 5.0 / 14.7 | 9.2 / 22.7 | 49/50 | 38/50 | 29/50 | 12/50 |
| pipeline_culvert | 2.6 / 6.3 | 4.1 / 9.1 | 6.8 / 14.4 | 10.4 / 22.2 | 47/50 | 41/50 | 28/50 | 15/50 |
| flooded_metro | 3.4 / 6.7 | 11.5 / 17.4 | 9.6 / 15.1 | 8.9 / 23.0 | 0/50 | 36/50 | 6/50 | 3/50 |
| reactor_building | 3.4 / 7.3 | 5.2 / 10.1 | 7.7 / 28.3 | 9.5 / 30.7 | 30/50 | 14/50 | 1/50 | 1/50 |
| earthquake_rubble | 15.1 / 18.1 | 7.4 / 12.3 | 4.5 / 11.6 | 4.5 / 15.5 | 18/50 | 12/50 | 5/50 | 1/50 |
| road_tunnel_fire | 3.6 / 7.1 | 4.5 / 10.1 | 8.4 / 19.8 | 15.5 / 36.9 | 50/50 | 30/50 | 0/50 | 0/50 |

## 2. Faults at 100 m (all environments pooled, plus nominal for comparison)

| Fault | Runs | Position error at link loss, med / p95 (m) | Home | Wall contact | Spoof rejected | NEES mean (ideal 2) |
|---|---|---|---|---|---|---|
| nominal | 400 | 6.08 / 16.24 | 113/400 | 230/400 | — | 3.4 |
| wheel_slip_burst | 400 | 8.74 / 18.27 | 114/400 | 245/400 | — | 6.8 |
| gyro_failure | 400 | 7.32 / 19.06 | 117/400 | 281/400 | — | 3.8 |
| gnss_spoof_jump | 400 | 5.73 / 17.87 | 79/400 | 226/400 | 400/400 | 3.6 |
| gnss_spoof_drift | 400 | 5.94 / 15.96 | 97/400 | 236/400 | 389/400 | 4.8 |
| gnss_spoof_drift_no_skygate | 400 | 7.95 / 11.94 | 97/400 | 252/400 | 13/400 | 91.9 |
| combined_worst | 400 | 10.28 / 22.17 | 112/400 | 262/400 | 378/400 | 6.1 |

## 3. The safety rule: return only if reported std ≤ threshold (all runs)

A good rule sends the robot back when it will make it and holds when it will not.

| Threshold | Sent back and got home | Sent back and failed (bad) | Held, would have made it | Held, would have failed (good) |
|---|---|---|---|---|
| 2 m | 373 | 485 | 893 | 2249 |
| 3 m | 572 | 714 | 694 | 2020 |
| 5 m | 638 | 1019 | 628 | 1715 |

## 4. Is the reported uncertainty honest? (no-fault runs)

Position NEES at link loss over 1600 runs: median 1.46, share above the 95 % bound (5.99): 14.5 % (ideal 5 %). Per environment:

| Environment | NEES median | Above 95 % bound |
|---|---|---|
| service_tunnel | 0.84 | 2 % |
| mine_collapse | 1.66 | 14 % |
| sewer_pipe | 0.77 | 1 % |
| pipeline_culvert | 0.74 | 1 % |
| flooded_metro | 3.00 | 22 % |
| reactor_building | 2.44 | 29 % |
| earthquake_rubble | 4.71 | 41 % |
| road_tunnel_fire | 1.25 | 6 % |
