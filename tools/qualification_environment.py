"""Reject uncontrolled injection into measured/synthetic fixture processes."""
from pathlib import Path
import re

# Loader controls interpret nonempty strings as paths or modes, not booleans.
# In particular "0" is not a harmless value for LD_PRELOAD/LD_AUDIT.
INJECTION_KEYS={
    "LD_PRELOAD","LD_AUDIT","LD_TRACE_LOADED_OBJECTS","LD_PROFILE","LD_PROFILE_OUTPUT",
    "LD_DEBUG","LD_DEBUG_OUTPUT","LD_DYNAMIC_WEAK","LD_HWCAP_MASK","LD_BIND_NOT",
    "CUDA_INJECTION64_PATH","CUDA_INJECTION32_PATH","NVTX_INJECTION64_PATH",
    "HSA_TOOLS_LIB","ROCP_TOOL_LIBRARIES","ROCP_METRICS","OMNITRACE_CONFIG_FILE",
    "HSA_OVERRIDE_GFX_VERSION",
}
INJECTION_PREFIXES=("ROCPROFILER_","ROCTRACER_","OMNITRACE_","CUDA_INJECTION","NVTX_INJECTION")


def validate_execution_environment(env,*,timed=False):
    """Fail before loading weights or starting GPU work, never alter user env."""
    for key,value in env.items():
        if value and (key in INJECTION_KEYS or key.startswith(INJECTION_PREFIXES)):
            raise ValueError(f"{key} is not permitted in a qualification process")
    for key in ("CUDA_LAUNCH_BLOCKING","HIP_LAUNCH_BLOCKING","AMD_SERIALIZE_KERNEL","AMD_SERIALIZE_COPY"):
        if timed and str(env.get(key,"")).strip().lower() not in ("","0","false","off"):
            raise ValueError(f"{key} is not permitted in a timed qualification process")
    lib=env.get("LD_LIBRARY_PATH")
    if lib:
        # Empty/relative entries depend on cwd; glibc also treats semicolons
        # as separators. No $ORIGIN/$LIB expansion is assumed by the guard.
        if ";" in lib or any(not d or "$" in d or not Path(d).is_absolute() or not Path(d).is_dir()
               for d in re.split(r"[:;]",lib)):
            raise ValueError("LD_LIBRARY_PATH must contain only absolute existing directories")
    # Process-local environment does not account for system-wide preloading.
    try:
        preload=Path("/etc/ld.so.preload").read_text()
    except FileNotFoundError:
        preload=""
    except OSError as exc:
        raise ValueError("cannot verify system loader preload configuration") from exc
    if any(line.partition("#")[0].strip() for line in preload.splitlines()):
        raise ValueError("system loader /etc/ld.so.preload is active during qualification")
