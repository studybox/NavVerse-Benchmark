"""Quaternion compatibility between Isaac Lab 2.x and 3.x."""

from importlib.metadata import version

ISAACLAB_MAJOR = int(version("isaaclab").split(".")[0])


def _reorder(quat, indices):
    """Reorder quaternion components along the last dimension."""
    if isinstance(quat, tuple):
        return tuple(quat[i] for i in indices)

    if isinstance(quat, list):
        return [quat[i] for i in indices]

    # NumPy arrays and PyTorch tensors, including batched inputs.
    return quat[..., list(indices)]


def lab_quat_from_wxyz(quat):
    """Legacy WXYZ -> Isaac Lab native ordering."""
    if ISAACLAB_MAJOR >= 3:
        return _reorder(quat, (1, 2, 3, 0))
    return quat


def lab_quat_from_xyzw(quat):
    """XYZW -> Isaac Lab native ordering."""
    if ISAACLAB_MAJOR >= 3:
        return quat
    return _reorder(quat, (3, 0, 1, 2))


def lab_quat_to_wxyz(quat):
    """Isaac Lab native ordering -> legacy WXYZ."""
    if ISAACLAB_MAJOR >= 3:
        return _reorder(quat, (3, 0, 1, 2))
    return quat


def lab_quat_to_xyzw(quat):
    """Isaac Lab native ordering -> XYZW."""
    if ISAACLAB_MAJOR >= 3:
        return quat
    return _reorder(quat, (1, 2, 3, 0))
