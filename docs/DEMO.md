# Showing Ariadne to a customer

Three things, for three situations:

| | Use it when | Needs |
|---|---|---|
| Replay page (`sim/demo/replay`) | sending a link, or as backup in a meeting | a browser |
| Video (`sim/demo/compose_demo.py`) | opening a meeting, a stand, an email | nothing |
| Live demo (`sim/demo/demo.sh`) | the customer wants to press the buttons | a computer with the setup in [MACOS.md](MACOS.md) |

## Live demo

```bash
bash sim/demo/demo.sh tunnel        # or: reactor, mine, metro
```

Open http://127.0.0.1:8765 after about 15 seconds. The console is reachable from this computer only. The robot stands
still for 12 seconds first, while Ariadne measures the gyro's bias. Do not skip that; explain it. Ctrl-C ends the demo.

| Button | What happens |
|---|---|
| Fake the GNSS | one false fix 40 m to the side, then a false track that drifts away slowly |
| Cut the radio | the robot gets no heartbeat and no commands. It stops, waits 10 s, then drives home if it is sure enough |
| Restore the radio | the robot stops driving itself. The operator has control |
| Drive in / Stop driving, arrow keys | the operator. They do nothing while the radio is cut |

`DEMO_AUTO=1` presses the buttons at fixed points, for a repeatable run. Run one mission at a time, and close other
heavy programs: Nav2, the physics and three cameras share the machine.

## A ten-minute walk-through

1. **Tunnel, driving in (2 min).** Point at the map: it is drawn by the robot's own laser, nothing was loaded. Blue is
   where the robot believes it is, white is where it really is. Only the simulator knows the white line.
2. **Fake the GNSS (1 min).** The red cross jumps away. The blue line does not follow, and the refused count goes up.
3. **Let the customer cut the radio (3 min).** Count the seconds. The robot stops within one second, waits ten, then
   turns round. The green line is Nav2's plan, the purple area its costmap.
4. **Restore the radio halfway (1 min).** The robot stops at once and waits for the operator.
5. **What it cannot do (2 min).** Say this before they ask. See below.
6. **What it needs from their robot (1 min).** Track speed, gyro, laser scan, a velocity input. [INTEGRATION.md](INTEGRATION.md)

## What to say about the limits

- Everything shown is simulation. No figure comes from a real robot yet.
- In long, straight, smooth tunnels the laser cannot see forward movement. Sudden slip is noticed
  from the accelerometer, but the lost distance usually cannot be measured there, so the robot holds when the link drops.
  Slip that builds up over several seconds is still missed: 7 to 9 m off in simulation, without the robot knowing
  ([TEST_CAMPAIGN.md](TEST_CAMPAIGN.md)). Those sites need surveyed markers or cameras.
- The video and the replay page were recorded before slip detection was added. The live demo runs the version with it.
- One blocked-track test, one run each: a hidden bar held the robot for 10 s while its tracks turned. With slip detection it
  ended 1.8 m from the entry. Without it, 6.0 m away, and it reported that it was home.
- The Gazebo missions go up to 30 m in, one run per mission. In the simplified campaign without laser correction,
  returns from beyond 50 m often failed.
- The computer needs headroom. One mine take ran on an overloaded Mac: speed commands reached the robot about 4 s late and it
  stood still 4.7 s after the cut (`results/demo/mine_collapse_9_relink_overloaded`). We discarded the take and filmed it again.
  Close other programs before a live demo. On a real robot the motor controller must also stop by itself when commands go stale.
- Fake GNSS within 10 m of the entry can get through if it moves slowly: 4 of 125 fixes did in one test, shifting the position 0.3 m.
- Do not claim certification, a field-proven product or a detection rate. There is none.
- It is navigation only, with no interface to weapons.

## Making the replay page and the video again

```bash
for m in tunnel reactor mine metro; do DEMO_AUTO=1 DEMO_FRAMES=1 bash sim/demo/demo.sh $m runs/demo/$m; done
python3 sim/demo/pack_replay.py runs/demo site tunnel reactor mine metro
python3 sim/demo/compose_demo.py --runs runs/demo --out ariadne_demo_detailed.mp4
```

`site/` is a static folder: any web server can show it (`python3 -m http.server -d site`). Every number on the page and in
the video is read from the recorded runs or from `results/`.
