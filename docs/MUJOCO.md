# Using MuJoCo with CARES

This branch adds MuJoCo support to the drone environment for single-agent and multi-agent reinforcement learning. 

The current integration uses Crazyflie drone models, firmware and communication libraries, and support for other drone types hasn't been added yet.

Runs with SAC and MASAC as well as MADDPG have ran successfully.
## Repositories

The integration uses the `dev/mujoco` branches of:

- https://github.com/UoA-CARES/drone_gym
- https://github.com/UoA-CARES/cares_reinforcement_learning
- https://github.com/UoA-CARES/CrazySim

The CrazySim branch references the CARES firmware and simulator forks.

## Current lab installation

The instructions below are for only the drone computer.

The current setup uses:

- The workspace at `~/drone_gym`.
- The Python environment at `~/drone_gym/.venv/drone`.
- Python 3.10 and MuJoCo 3.3.7.
- An Ubuntu 22.04 firmware container named `cares-mujoco-fw-2204`.
- The compiled firmware executable at `/work/build/cf2` inside that container.

The container uses host networking so the firmware, simulator and CARES can communicate.

The existing `setup.sh` and Dockerfile do not yet reproduce this installation. Some Python dependency conflicts also still need to be fixed.

## Starting the firmware supervisor

The supervisor starts and restarts the simulated firmware when CARES requests it.

First, make sure the existing container is running:

```bash
sudo docker start cares-mujoco-fw-2204
```

Then start the supervisor in a dedicated host terminal:

```bash
sudo -v
sudo -n docker exec -i cares-mujoco-fw-2204 python3 -u - \
  < ~/drone_gym/scripts/mujoco/firmware_supervisor.py
```

Leave this terminal open during training. Only one supervisor should be running.

## Running a short training test

Open another host terminal and activate the Python environment:

```bash
source ~/drone_gym/.venv/drone/bin/activate
cd ~/drone_gym/cares_reinforcement_learning
```

For a short two-agent MADDPG test, run:

```bash
CARES_MUJOCO_MANAGED=1 CUDA_VISIBLE_DEVICES="" cares-rl train \
  --run-name mujoco_MASAC_check \
  cli --seeds 10 --max_workers 1 \
  --record_eval_video 0 --record_plot 0 \
  --number_eval_episodes 1 --number_steps_per_evaluation 1000 \
  marl_drone --task marl_move_to_targets_2d \
  --num_agents 2 --use_simulator 1 --simulator_backend mujoco \
  MASAC --max_steps_training 100 --max_steps_exploration 32 \
  --batch_size 16 --buffer_size 1000
```

Replace `MASAC` with `MADDPG` to test MADDPG.

`CARES_MUJOCO_MANAGED=1` lets CARES launch and restart MuJoCo automatically. 

`CUDA_VISIBLE_DEVICES=""` makes this test use the CPU, which seems to work fine, and I have not tested using the GPU yet.

The current set up uses fixed ports, so simultaneous experiments would interfere with each other.

## How recovery works

If a drone interface reports a fatal fault, CARES closes the old connections, restarts MuJoCo and both firmware instances, and reconnects the drones before resetting the task.

When training closes normally, CARES lands the drones and stops MuJoCo. The firmware remains under the supervisor’s control.

## Stopping the supervisor

After training has ended and MuJoCo has closed, run:

```bash
python3 - <<'PY'
import json
import socket

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
    connection.settimeout(15)
    connection.connect(("127.0.0.1", 19901))
    connection.send(json.dumps({"command": "shutdown"}).encode())
    print(json.loads(connection.recv(4096)))
PY
```

This stops the firmware processes owned by the supervisor and closes the supervisor. The Docker container remains running.

## Logs and communication ports

Training results are saved under `~/cares_rl_logs`.

MuJoCo logs are saved as:

```text
~/drone_gym/logs/mujoco-managed-*.log
```

Firmware logs are stored inside the container:

```text
/work/cares-managed/<agent>/firmware.log
```

The processes use these ports:

| Port | Purpose |
|---|---|
| `19850 + agent index` | CARES drone connections |
| `19950 + agent index` | Firmware–simulator communication |
| `19900` | MuJoCo reset and position queries |
| `19901` | Firmware supervisor |
