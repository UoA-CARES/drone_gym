"""Run inside the firmware container; manage only child firmware processes."""

import json
import socket
import subprocess
from pathlib import Path

processes = []
logs = []


def stop_firmware():
    for process in processes:
        if process.poll() is None:
            process.terminate()

    for process in processes:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    processes.clear()

    for log in logs:
        log.close()
    logs.clear()


def start_firmware(count):
    stop_firmware()

    try:
        for index in range(count):
            directory = Path("/work/cares-managed") / str(index)
            directory.mkdir(parents=True, exist_ok=True)

            log = (directory / "firmware.log").open("a")
            logs.append(log)

            process = subprocess.Popen(
                ["/work/build/cf2", str(19950 + index)],
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            processes.append(process)

    except Exception:
        stop_firmware()
        raise


def main():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
        server.bind(("127.0.0.1", 19901))
        print("Firmware supervisor ready on 127.0.0.1:19901", flush=True)

        try:
            while True:
                packet, address = server.recvfrom(4096)
                shutdown = False

                try:
                    request = json.loads(packet)
                    if not isinstance(request, dict):
                        raise ValueError("Expected a JSON object.")

                    command = request.get("command")

                    if command == "restart":
                        count = request.get("num_agents")
                        if type(count) is not int or not 1 <= count <= 8:
                            raise ValueError(
                                "num_agents must be an integer from 1 to 8."
                            )
                        start_firmware(count)

                    elif command == "shutdown":
                        stop_firmware()
                        shutdown = True

                    elif command != "status":
                        raise ValueError("Unknown command.")

                    reply = {
                        "ok": True,
                        "running": [p.poll() is None for p in processes],
                        "pids": [p.pid for p in processes],
                    }

                except Exception as error:
                    reply = {"ok": False, "error": str(error)}

                server.sendto(json.dumps(reply).encode(), address)
                print("Supervisor reply:", reply, flush=True)

                if shutdown:
                    break

        except KeyboardInterrupt:
            pass
        finally:
            stop_firmware()

    print("Firmware supervisor stopped.", flush=True)


if __name__ == "__main__":
    main()
