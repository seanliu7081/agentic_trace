"""Physical GPU selection for the contact learner and render-only processes."""
import os
import json
import subprocess
import ctypes
import uuid


def parse_gpus(value):
    indices = tuple(int(i) for i in (value.split(",") if isinstance(value, str) else value))
    if not indices or len(set(indices)) != len(indices) or any(i not in (0, 1, 2) for i in indices):
        raise ValueError("Select distinct physical GPUs from 0,1,2")
    return indices


def configure_egl_worker(gpu):
    (physical,) = parse_gpus([gpu])
    if "GCP_DEVICE_SCOPE_UUIDS" not in os.environ:
        from .gcp_device_scope import apply_scope
        apply_scope((physical,))
    # A render worker needs EGL only. In particular an EGL minor of 3 on
    # this host denotes physical GPU 0, and must never enter CUDA's allowlist.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
    from .render import egl_device
    egl_device(physical)


def current_egl_uuid():
    """Read the hardware UUID of the current EGL display after the first render."""
    from OpenGL import EGL
    query_display = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_ssize_t))(
        EGL.eglGetProcAddress("eglQueryDisplayAttribEXT"))
    query_binary = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))(
        EGL.eglGetProcAddress("eglQueryDeviceBinaryEXT"))
    device, size = ctypes.c_ssize_t(), ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    # EGL_DEVICE_EXT, EGL_DEVICE_UUID_EXT (EGL_EXT_device_persistent_id).
    if not (query_display(ctypes.cast(EGL.eglGetCurrentDisplay(), ctypes.c_void_p), 0x322C, ctypes.byref(device))
            and query_binary(device.value, 0x335C, 16, raw, ctypes.byref(size)) and size.value == 16):
        raise RuntimeError("Could not attest the physical EGL device")
    return "GPU-" + str(uuid.UUID(bytes=bytes(raw)))


def physical_uuids(gpus):
    allowed = parse_gpus(gpus)
    if "GCP_DEVICE_SCOPE_UUIDS" in os.environ:
        declared = json.loads(os.environ["GCP_DEVICE_SCOPE_UUIDS"])
        return {i: declared[str(i)] for i in allowed}
    rows = subprocess.check_output(["nvidia-smi", "-i", ",".join(map(str, allowed)), "--query-gpu=index,uuid",
                                    "--format=csv,noheader"], text=True, timeout=10)
    mapping = {int(idx): uid.strip() for idx, uid in (row.split(",") for row in rows.splitlines())}
    if set(mapping) != set(allowed):
        raise RuntimeError("Could not identify all requested GPU UUIDs")
    return mapping


def configure_learner(device):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return None
    if device != "cuda:0":
        raise ValueError("The GCP learner must use physical GPU 0 (cuda:0)")
    uid = physical_uuids([0])[0]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uid
    # The parent does no EGL rendering. robosuite validates inherited EGL
    # ordinals against CUDA visibility at import, before workers are forked.
    os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
    return uid
