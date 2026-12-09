import os
import json
from pathlib import Path

import torch


def enabled():
    return os.environ.get(
        "NAVVERSE_VELOCITY_TEST", "0"
    ) == "1"


class VelocityDiagnostic:


    PHASES = [
        ("initial_stabilize", 3.0, [0.0, 0.0, 0.0])
    ]

    for _name, _command in [
        ("forward_010", [0.10, 0.0, 0.0]),
        ("forward_020", [0.20, 0.0, 0.0]),
        ("forward_025", [0.25, 0.0, 0.0]),
        ("forward_030", [0.30, 0.0, 0.0]),
        ("forward_040", [0.40, 0.0, 0.0]),
        ("forward_050", [0.50, 0.0, 0.0]),
        ("forward_075", [0.75, 0.0, 0.0]),
        ("forward_100", [1.00, 0.0, 0.0]),
        ("backward_025", [-0.25, 0.0, 0.0]),
        ("backward_050", [-0.50, 0.0, 0.0]),
        ("lateral_left", [0.0, 0.25, 0.0]),
        ("lateral_right", [0.0, -0.25, 0.0]),
        ("yaw_left_025", [0.0, 0.0, 0.25]),
        ("yaw_left_050", [0.0, 0.0, 0.50]),
        ("yaw_left_100", [0.0, 0.0, 1.00]),
        ("yaw_right_050", [0.0, 0.0, -0.50]),
        ("yaw_right_100", [0.0, 0.0, -1.00]),
    ]:
        PHASES.append((_name, 5.0, _command))
        PHASES.append(
            ("recovery_" + _name, 3.0, [0.0, 0.0, 0.0])
        )

    def __init__(self, wrapper):

        if wrapper.robot_name != "spot":
            raise RuntimeError(
                "Velocity diagnostic currently supports Spot only"
            )

        self.wrapper = wrapper
        self.dt = float(wrapper.manager_env.step_dt)
        self.index = 0
        self.finished = False
        self.last_phase = None

        self.schedule = []

        for name, duration, command in self.PHASES:
            n = round(duration / self.dt)
            self.schedule.extend(
                [(name, command)] * n
            )

        self.path = Path(
            os.environ.get(
                "NAVVERSE_VELOCITY_LOG",
                "velocity_tracking.jsonl"
            )
        ).expanduser()

        self.path.parent.mkdir(
            parents=True, exist_ok=True
        )

        self.file = self.path.open("x", buffering=1)

        print(
            f"[VEL_TEST] dt={self.dt}, "
            f"steps={len(self.schedule)}, "
            f"output={self.path}",
            flush=True
        )

    @staticmethod
    def array(value):

        if hasattr(value, "torch"):
            value = value.torch

        if isinstance(value, torch.Tensor):
            return (
                value.detach()
                .cpu()
                .tolist()
            )

        raise TypeError(
            f"Unexpected state type: {type(value)}"
        )

    def state(self):

        data = self.wrapper.scene["robot"].data

        return {
            "linear_velocity_b":
                self.array(data.root_lin_vel_b[0])
                if isinstance(data.root_lin_vel_b, torch.Tensor)
                else self.array(data.root_lin_vel_b.torch[0]),

            "angular_velocity_b":
                self.array(data.root_ang_vel_b.torch[0]),

            "position_w":
                self.array(data.root_pos_w.torch[0]),

            "quaternion_w":
                self.array(data.root_quat_w.torch[0]),

            "projected_gravity_b":
                self.array(data.projected_gravity_b.torch[0]),
        }

    def command(self, original_command):

        if self.finished:
            return torch.zeros_like(original_command)

        phase, reference = self.schedule[self.index]

        if phase != self.last_phase:
            print(
                f"[VEL_TEST] phase={phase}, "
                f"t={self.index * self.dt:.3f}, "
                f"reference={reference}",
                flush=True
            )
            self.last_phase = phase

        command = torch.zeros_like(original_command)

        command[..., :3] = torch.tensor(
            reference,
            device=command.device,
            dtype=command.dtype
        )

        return command

    def before(self, command):

        if self.finished:
            return

        self.record = {
            "step": self.index,
            "time_before": self.index * self.dt,
            "phase": self.schedule[self.index][0],
            "reference": self.array(command[0]),
            "state_before": self.state(),
        }

    def policy(self, observation, action):

        if self.finished:
            return

        self.record["policy_observation"] = (
            self.array(observation["policy"][0])
        )

        self.record["policy_action"] = (
            self.array(action[0])
        )

    def after(self, done):

        if self.finished:
            return

        self.record["time_after"] = (
            (self.index + 1) * self.dt
        )

        self.record["state_after"] = self.state()

        terminated = bool(
            torch.as_tensor(done).any().item()
        )

        self.record["done"] = terminated

        self.file.write(
            json.dumps(self.record) + "\n"
        )

        self.index += 1

        if terminated or self.index >= len(self.schedule):

            self.finished = True
            self.file.close()

            print(
                f"[VEL_TEST] FINISHED "
                f"steps={self.index}, "
                f"terminated={terminated}, "
                f"output={self.path}",
                flush=True
            )
