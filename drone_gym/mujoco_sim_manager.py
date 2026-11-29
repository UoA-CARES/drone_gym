"""Interface to an externally started single-drone MuJoCo simulator."""

import json
import socket
import time

from drone_gym.sim_manager import SimManager


class MuJoCoSimManager(SimManager):
    def __init__(self):
        super().__init__(
            enable_target_marker=False,
            enable_boundary_lines=False,
        )

    def _request(self, message):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
            connection.settimeout(3)
            connection.connect(("127.0.0.1", 19900))
            connection.send(json.dumps(message).encode())
            reply = json.loads(connection.recv(4096))

        if not isinstance(reply, dict) or "ok" not in reply:
            raise RuntimeError("Invalid MuJoCo control reply.")
        return reply

    def start_sim(self):
        reply = self._request({"command": "get_state"})
        if not reply["ok"]:
            raise RuntimeError(f"MuJoCo readiness check failed: {reply}")
        print("[MUJOCO] Connected to externally started simulator.")
        print("[MUJOCO] Target and boundary graphics are not implemented.")
        return True

    def stop_sim(self):
        # These processes were started by the user, so leave them running.
        print("[MUJOCO] Interface closed; external simulator remains running.")

    def restart_sim(self):
        raise RuntimeError(
            "Restart the MuJoCo and container firmware processes manually."
        )

    def set_drone_pose(self, drone_id, x, y, z, orientation):
        if drone_id != 0:
            raise ValueError("This integration currently supports one drone.")
        if any(float(angle) != 0 for angle in orientation):
            raise ValueError("Only upright resets are currently supported.")

        deadline = time.monotonic() + 5
        while True:
            reply = self._request({
                "command": "reset",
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
        state = self._request({"command": "get_state"})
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
