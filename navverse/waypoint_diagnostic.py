import os
import json
import time
from pathlib import Path

import numpy as np
import torch


def enabled():
    return os.environ.get(
        "NAVVERSE_WAYPOINT_TRACE", "0"
    ) == "1"


def serialize(value):
    if hasattr(value, "torch"):
        value = value.torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(k): serialize(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    if value is None:
        return None

    return repr(value)


class WaypointDiagnostic:

    def __init__(self, sim):
        self.sim = sim
        self.index = 0

        folder = Path(
            os.environ.get(
                "NAVVERSE_WAYPOINT_TRACE_DIR",
                "~/navverse_waypoint_trace"
            )
        ).expanduser()

        folder.mkdir(parents=True, exist_ok=True)

        self.path = folder / (
            f"waypoint_trace_{os.getpid()}.jsonl"
        )

        self.file = self.path.open("x", buffering=1)

        print(
            f"[WAYPOINT_TRACE] Output: {self.path}",
            flush=True
        )

    def state(self):
        sim = self.sim
        idx = sim.robot_index

        data = sim.env.scene["robot"].data

        def get(name):
            value = getattr(data, name)
            if hasattr(value, "torch"):
                value = value.torch
            return serialize(value[idx])

        return {
            "position_w": get("root_pos_w"),
            "quaternion_w": get("root_quat_w"),
            "linear_velocity_b": get("root_lin_vel_b"),
            "angular_velocity_b": get("root_ang_vel_b"),
            "projected_gravity_b": get(
                "projected_gravity_b"
            ),
        }

    def before(self, command):
        sim = self.sim

        self.record = {
            "step": self.index,
            "wall_time_ns": time.time_ns(),
            "timing": serialize(
                sim._state_timing_payload()
            ),
            "commands_source": serialize(
                sim.commands_source
            ),
            "waypoints": serialize(sim.waypoints),
            "command": serialize(command),
            "state_before": self.state(),
        }

    def after(self, done):
        sim = self.sim

        self.record["state_after"] = self.state()
        self.record["done"] = serialize(done)

        self.record["timing_after"] = serialize(
            sim._state_timing_payload()
        )

        self.record["policy_action"] = serialize(
            getattr(sim.env, "low_level_action", None)
        )

        self.file.write(
            json.dumps(self.record) + "\n"
        )

        self.index += 1

        if self.index % 100 == 0:
            print(
                f"[WAYPOINT_TRACE] "
                f"Recorded {self.index} steps",
                flush=True
            )
