"""Quaternion convention compatibility between Isaac Lab versions."""

from importlib.metadata import version

ISAACLAB_MAJOR = int(version("isaaclab").split(".")[0])


def lab_quat_from_wxyz(quat):
    """Convert a legacy WXYZ quaternion to Isaac Lab's native ordering."""
    w, x, y, z = quat

    if ISAACLAB_MAJOR >= 3:
        return (x, y, z, w)

    return (w, x, y, z)
