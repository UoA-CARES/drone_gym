"""Interface to an externally started single-drone MuJoCo simulator."""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import socket
import time

from drone_gym.sim_manager import SimManager


class MuJoCoSimManager(SimManager):
    def __init__(self, num_agents=1):
        super().__init__(
            enable_target_marker=False,
            enable_boundary_lines=False,
        )

        self.num_agents = num_agents
        self.managed = os.environ.get("CARES_MUJOCO_MANAGED") == "1"
        self._managed_process = None
        self._managed_log = None

    def _request(self, message):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
            connection.settimeout(3)
            connection.connect(("127.0.0.1", 19900))
            connection.send(json.dumps(message).encode())
            reply = json.loads(connection.recv(4096))

        if not isinstance(reply, dict) or "ok" not in reply:
            raise RuntimeError("Invalid MuJoCo control reply.")
        return reply

    def _supervisor_request(self, message):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
            connection.settimeout(15)
            connection.connect(("127.0.0.1", 19901))
            connection.send(json.dumps(message).encode())
            reply = json.loads(connection.recv(4096))
        if not reply.get("ok"):
            raise RuntimeError(f"Firmware supervisor error: {reply}")
        return reply

    def _start_managed(self):
        if (
            self._managed_process is not None
            and self._managed_process.poll() is None
        ):
            return True

        project = Path(__file__).resolve().parents[1]
        firmware = project / "CrazySim/crazyflie-firmware"
        simulator = (
            firmware
            / "tools/crazyflie-simulation/simulator_files/mujoco/crazysim.py"
        )
        if not simulator.is_file():
            raise RuntimeError(f"Simulator file missing: {simulator}")

        status = self._supervisor_request({
            "command": "restart",
            "num_agents": self.num_agents,
        })
        if (
            len(status["running"]) != self.num_agents
            or not all(status["running"])
        ):
            raise RuntimeError(f"Firmware startup failed: {status}")

        columns = math.ceil(math.sqrt(self.num_agents))
        rows = math.ceil(self.num_agents / columns)
        positions = [
            f"{(i % columns - (columns - 1) / 2) * 0.8},"
            f"{(i // columns - (rows - 1) / 2) * 0.8}"
            for i in range(self.num_agents)
        ]

        log_directory = project / "logs"
        log_directory.mkdir(exist_ok=True)
        log_path = log_directory / f"mujoco-managed-{time.time_ns()}.log"
        environment = os.environ.copy()
        environment["CARES_MUJOCO_CONTROL_PORT"] = "19900"

        try:
            self._managed_log = log_path.open("w")
            self._managed_process = subprocess.Popen(
                [
                    sys.executable, "-u", str(simulator),
                    "--model-type", "cf2x_L250",
                    "--port", "19950",
                    "--vis",
                    "--dt", "0.001",
                    "--", *positions,
                ],
                cwd=firmware,
                env=environment,
                stdout=self._managed_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            print(f"[MUJOCO] Managed simulator log: {log_path}")

            deadline = time.monotonic() + 60
            first_time = None
            while time.monotonic() < deadline:
                if self._managed_process.poll() is not None:
                    raise RuntimeError(
                        f"MuJoCo exited during startup. Read {log_path}"
                    )
                try:
                    reply = self._request({"command": "get_state"})
                except (OSError, ValueError, RuntimeError):
                    time.sleep(0.2)
                    continue

                if (
                    reply.get("ok")
                    and reply.get("num_agents") == self.num_agents
                ):
                    current_time = reply["simulation_time"]
                    if first_time is None:
                        first_time = current_time
                    elif current_time - first_time >= 1.0:
                        status = self._supervisor_request({
                            "command": "status"
                        })
                        if (
                            len(status["running"]) == self.num_agents
                            and all(status["running"])
                        ):
                            print("[MUJOCO] Managed simulation is advancing.")
                            return True
                        raise RuntimeError(f"Firmware exited: {status}")

                time.sleep(0.2)

            raise RuntimeError(f"MuJoCo startup timed out. Read {log_path}")

        except Exception:
            self.stop_sim()
            raise

    def start_sim(self):
        if self.managed:
            return self._start_managed()

        reply = self._request({"command": "get_state"})
        if not reply["ok"]:
            raise RuntimeError(f"MuJoCo readiness check failed: {reply}")
        if reply.get("num_agents") != self.num_agents:
            raise RuntimeError(
                f"Expected {self.num_agents} drones, "
                f"but simulator reports {reply.get('num_agents')}. "
                "Restart MuJoCo with the updated reset interface enabled."
            )
        print("[MUJOCO] Connected to externally started simulator.")
        print("[MUJOCO] Target and boundary graphics are not implemented.")
        return True

    def stop_sim(self):
        if not self.managed:
            print("[MUJOCO] External simulator remains running.")
            return

        process = self._managed_process
        try:
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        finally:
            self._managed_process = None
            if self._managed_log is not None:
                self._managed_log.close()
                self._managed_log = None

        print("[MUJOCO] Managed simulator stopped.")
        print("[MUJOCO] Firmware remains under supervisor control.")

    def restart_sim(self):
        if not self.managed:
            raise RuntimeError(
                "Automatic recovery requires CARES_MUJOCO_MANAGED=1."
            )
        print("[MUJOCO] Restarting the world and all firmware instances.")
        self.stop_sim()
        return self.start_sim()

    def set_drone_pose(self, drone_id, x, y, z, orientation):
        if type(drone_id) is not int or not (
            0 <= drone_id < self.num_agents
        ):
            raise ValueError("Invalid drone ID.")
        if any(float(angle) != 0 for angle in orientation):
            raise ValueError("Only upright resets are currently supported.")

        deadline = time.monotonic() + 5
        while True:
            reply = self._request({
                "command": "reset",
                "agent_id": drone_id,
                "position": [float(x), float(y), float(z)],
            })
            if reply["ok"]:
                break

            error = reply.get("error", "Unknown reset error")
            if "Land and stop the motors" not in error:
                raise RuntimeError(error)
            if time.monotonic() >= deadline:
                raise RuntimeError(error)
            time.sleep(0.1)

        time.sleep(0.1)
        state = self._request({
            "command": "get_state",
            "agent_id": drone_id,
        })
        if not state["ok"]:
            raise RuntimeError(f"Position verification failed: {state}")

        actual = state["actual_position"]
        expected = [x, y, z]
        if any(abs(a - b) > 0.03 for a, b in zip(actual, expected)):
            raise RuntimeError(f"Reset position mismatch: {actual}")

        return True

    def set_visual_boundary_lines(self, **kwargs):
        return False

    def set_visual_target_marker_position(self, **kwargs):
        return False
