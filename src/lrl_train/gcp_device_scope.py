"""Restrict inherited device-node access before starting a GCP process on this host."""
import argparse
import ctypes as ct
import json
import os
import platform
from pathlib import Path
from uuid import UUID

from .gcp_devices import parse_gpus


# Physical nvidia-smi index -> kernel device minor on this instance.
GPU_MINOR = {0: 3, 1: 2, 2: 1, 3: 0, 4: 7, 5: 6, 6: 5, 7: 4}
SCOPE_ENV = "GCP_DEVICE_SCOPE_UUIDS"
READ_WRITE_FILE = (1 << 2) | (1 << 1)


class PathRule(ct.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ct.c_uint64), ("parent_fd", ct.c_int32)]


def _device_inventory(physical_gpus):
    """Read the kernel's device assignments without opening a GPU node."""
    devices = {}
    for info in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields = dict(line.split(":", 1) for line in info.read_text().splitlines() if ":" in line)
        devices[int(fields["Device Minor"])] = (fields["GPU UUID"].strip(), fields["Bus Location"].strip())
    uuids, nodes = {}, []
    for physical in physical_gpus:
        # NVML can enumerate device nodes even with nvidia-smi -i. Bootstrap
        # the allowlist from this host's verified PCI order before loading it.
        minor = GPU_MINOR[physical]
        gpu_uuid, bus = devices[minor]
        if sorted(b for _, b in devices.values()).index(bus) != physical:
            raise RuntimeError("GPU minor and PCI ordering disagree with this host's device map")
        UUID(gpu_uuid.removeprefix("GPU-"))
        drm = Path("/sys/bus/pci/devices") / bus / "drm"
        render_nodes = [p.name for p in drm.iterdir() if p.name.startswith(("card", "renderD"))
                        and (Path("/dev/dri") / p.name).is_char_device()]
        if not any(name.startswith("renderD") for name in render_nodes):
            raise RuntimeError(f"No DRM render node for GPU {physical} at {bus}")
        nodes.extend(Path("/dev/dri") / name for name in render_nodes)
        character_device = Path(f"/dev/nvidia{minor}")
        if not character_device.is_char_device():
            raise RuntimeError(f"Missing GPU {physical} device node {character_device}")
        nodes.append(character_device)
        uuids[str(physical)] = gpu_uuid
    return uuids, nodes


def device_inventory(physical_gpus):
    return _device_inventory(parse_gpus(physical_gpus))


def apply_scope(physical_gpus):
    return _restrict_to_devices(device_inventory(physical_gpus))


def apply_episode_scope(physical_gpu):
    """Restrict both rendering and compute to the caller's single physical GPU."""
    return _restrict_to_devices(_device_inventory((physical_gpu,)))


def _restrict_to_devices(inventory):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("GCP device isolation requires the Linux Landlock syscall ABI")
    # Landlock restricts future opens. A pre-opened GPU descriptor could survive it.
    inherited = []
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target.startswith(("/dev/nvidia", "/dev/dri/", "/dev/vfio/", "/dev/kfd")):
            inherited.append(target)
    if inherited:
        raise RuntimeError(f"Install the GCP device scope before opening GPU descriptors: {inherited}")

    uuids, allowed_gpu_nodes = inventory
    libc = ct.CDLL(None, use_errno=True)

    def checked(result):
        if result < 0:
            error = ct.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    # Only open-for-read/write is restricted. Normal directory enumeration,
    # file creation, stdout/stderr, anonymous pipes and process execution continue.
    # A root-wide rule would also admit /dev, so allow its siblings individually.
    paths = [p for p in Path("/").iterdir() if p.name != "dev" and not p.is_symlink()]
    for path in Path("/dev").iterdir():
        if not path.is_symlink() and not path.name.startswith(("nvidia", "dri", "vfio", "kfd")):
            paths.append(path)
    paths += [p for name in ("nvidiactl", "nvidia-modeset", "nvidia-uvm", "nvidia-uvm-tools")
              if (p := Path("/dev") / name).is_char_device()]
    paths.extend(allowed_gpu_nodes)

    # Linux asm-generic / x86_64: create_ruleset, add_rule, restrict_self.
    abi = checked(libc.syscall(444, ct.c_void_p(), ct.c_size_t(0), 1))
    if abi < 1:
        raise RuntimeError("The kernel cannot enforce Landlock path rules")
    mask = ct.c_uint64(READ_WRITE_FILE)
    ruleset = checked(libc.syscall(444, ct.byref(mask), ct.sizeof(mask), 0))
    try:
        for path in paths:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                checked(libc.syscall(445, ruleset, 1, ct.byref(PathRule(mask.value, fd)), 0))
            finally:
                os.close(fd)
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(446, ruleset, 0))
    finally:
        os.close(ruleset)
    os.environ[SCOPE_ENV] = json.dumps(uuids, sort_keys=True)
    return uuids


def scoped_egl_ordinal(physical):
    """Find the persistent UUID on the restricted EGL device list (ordinals may shift)."""
    wanted = json.loads(os.environ[SCOPE_ENV]).get(str(physical))
    if not wanted:
        raise ValueError(f"Physical GPU {physical} is outside the inherited device scope")
    from mujoco.egl import egl_ext as egl

    address = egl.eglGetProcAddress("eglQueryDeviceBinaryEXT")
    if not address:
        raise RuntimeError("EGL_EXT_device_persistent_id is required to identify scoped GPUs")
    query = ct.CFUNCTYPE(ct.c_uint32, ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_void_p,
                         ct.POINTER(ct.c_int32))(address)
    for ordinal, device in enumerate(egl.eglQueryDevicesEXT(max_devices=64)):
        raw, size = (ct.c_ubyte * 16)(), ct.c_int32()
        if not query(device, 0x335C, 16, raw, ct.byref(size)):  # EGL_DEVICE_UUID_EXT
            egl.eglGetError()  # Providers without persistent IDs can share this device list.
            continue
        if size.value == 16 and "GPU-" + str(UUID(bytes=bytes(raw))) == wanted:
            return ordinal
    raise RuntimeError(f"EGL cannot find physical GPU {physical} ({wanted}) in the restricted domain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, type=parse_gpus, help="Allowed physical GPU indices")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("expected an executable after --")
    apply_scope(args.gpus)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
