# Ariadne test campaign: 4000 runs, 4000 distinct procedural tunnels

Simulation only. Wheels + calibrated gyro + gated fixes (camera odometry off, as shipped). Return with a corridor-following local planner. 'Home' = stopped within 3 m of the entry.

## 1. Drift and return by environment and mission length (no faults)

| Environment | 25 m: drift med / p95 (%) | 50 m: drift med / p95 (%) | 100 m: drift med / p95 (%) | 200 m: drift med / p95 (%) | 25 m: home | 50 m: home | 100 m: home | 200 m: home |
|---|---|---|---|---|---|---|---|---|
| service_tunnel | 3.0 / 6.3 | 3.3 / 7.0 | 3.9 / 10.4 | 5.1 / 16.7 | 50/50 | 39/50 | 16/50 | 3/50 |
| mine_collapse | 2.6 / 6.4 | 7.0 / 11.3 | 4.6 / 11.7 | 5.3 / 16.6 | 23/50 | 24/50 | 13/50 | 5/50 |
| sewer_pipe | 3.2 / 5.9 | 4.3 / 8.4 | 5.0 / 13.8 | 8.2 / 23.0 | 49/50 | 41/50 | 31/50 | 12/50 |
| pipeline_culvert | 3.1 / 5.6 | 4.3 / 9.2 | 5.5 / 12.7 | 8.7 / 23.7 | 50/50 | 42/50 | 32/50 | 19/50 |
| flooded_metro | 2.7 / 6.1 | 11.9 / 17.1 | 9.7 / 16.4 | 8.3 / 19.8 | 0/50 | 39/50 | 4/50 | 1/50 |
| reactor_building | 3.3 / 6.1 | 4.7 / 11.6 | 7.3 / 26.9 | 9.7 / 30.8 | 31/50 | 17/50 | 2/50 | 2/50 |
| earthquake_rubble | 14.4 / 18.6 | 7.7 / 12.0 | 4.2 / 10.6 | 4.5 / 16.3 | 22/50 | 15/50 | 2/50 | 2/50 |
| road_tunnel_fire | 3.2 / 6.4 | 4.7 / 8.9 | 8.0 / 19.0 | 16.6 / 37.6 | 50/50 | 34/50 | 1/50 | 0/50 |

## 2. Faults at 100 m (all environments pooled, plus nominal for comparison)

| Fault | Runs | Position error at link loss, med / p95 (m) | Home | Wall contact | Spoof rejected | NEES mean (ideal 2) |
|---|---|---|---|---|---|---|
| nominal | 400 | 5.78 / 16.40 | 101/400 | 219/400 | — | 2.7 |
| wheel_slip_burst | 400 | 8.80 / 17.51 | 86/400 | 246/400 | — | 5.3 |
| gyro_failure | 400 | 7.25 / 19.62 | 133/400 | 277/400 | — | 3.2 |
| gnss_spoof_jump | 400 | 5.60 / 15.87 | 94/400 | 238/400 | 400/400 | 3.0 |
| gnss_spoof_drift | 400 | 5.80 / 15.85 | 103/400 | 240/400 | 389/400 | 2.8 |
| gnss_spoof_drift_no_skygate | 400 | 5.65 / 12.16 | 102/400 | 243/400 | 5/400 | 9.8 |
| combined_worst | 400 | 10.44 / 21.37 | 119/400 | 261/400 | 378/400 | 4.9 |

## 3. The safety rule: return only if reported std ≤ threshold (all runs)

A good rule sends the robot back when it will make it and holds when it will not.

| Threshold | Sent back and got home | Sent back and failed (bad) | Held, would have made it | Held, would have failed (good) |
|---|---|---|---|---|
| 2 m | 293 | 208 | 1015 | 2484 |
| 3 m | 472 | 410 | 836 | 2282 |
| 5 m | 664 | 941 | 644 | 1751 |

## 4. Is the reported uncertainty honest? (no-fault runs)

Position NEES at link loss over 1600 runs: median 1.01, share above the 95 % bound (5.99): 10.9 % (ideal 5 %). Per environment:

| Environment | NEES median | Above 95 % bound |
|---|---|---|
| service_tunnel | 0.54 | 2 % |
| mine_collapse | 1.16 | 6 % |
| sewer_pipe | 0.66 | 1 % |
| pipeline_culvert | 0.59 | 0 % |
| flooded_metro | 1.92 | 12 % |
| reactor_building | 2.05 | 24 % |
| earthquake_rubble | 4.05 | 38 % |
| road_tunnel_fire | 0.86 | 4 % |
