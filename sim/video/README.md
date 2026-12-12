# Demonstration video

1. Record missions with cameras (inside `osrf/ros:jazzy-desktop-full`, see `sim/gazebo_e2e`):

   ```bash
   E2E_FRAMES=1 E2E_SPOOF=1 bash sim/gazebo_e2e/run_e2e.sh runs/video/service_tunnel 23 service_tunnel 30 3.0
   E2E_FRAMES=1 bash sim/gazebo_e2e/run_e2e.sh runs/video/reactor_building 10 reactor_building 20 3.0
   E2E_FRAMES=1 bash sim/gazebo_e2e/run_e2e.sh runs/video/flooded_metro 1 flooded_metro 25 3.0
   E2E_FRAMES=1 bash sim/gazebo_e2e/run_e2e.sh runs/video/mine_collapse 1 mine_collapse 20 3.0
   ```

2. Compose: `python3 sim/video/compose_video.py --runs runs/video --out ariadne_demo.mp4 --campaign-png results/campaign/drift_and_return.png`

Short cut (1080p, or `--square` for 1080×1080): `python3 sim/video/compose_demo.py --runs runs/video --campaign results/campaign --out ariadne_demo_short.mp4 [--field field.json]`.
The field-trial lines and kit card come from `FIELD` in the script and can be overridden with `--field`.

All on-screen numbers come from the recorded runs (Gazebo ground truth, ariadne_odometry, ariadne_return).
