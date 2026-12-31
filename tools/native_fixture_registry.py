"""Read-only runtime capability inventory. Fixture coverage is still explicit."""
from pathlib import Path
import json
import re

PATH=Path(__file__).with_name("native_projection_registry.json")


def load_registry(path=None):
    if path is None:path=PATH
    try:
        rows=json.loads(Path(path).read_text())
        if not isinstance(rows,list):return {}
        result={};names=set()
        for row in rows:
            w=row["wire"];name=row["name"];hsaco=row["required_hsaco"];syms=row["required_symbols"]
            if (type(w) is not int or w<0 or name in names or w in result
                    or not re.fullmatch(r"[A-Z0-9_]+",name)
                    or not isinstance(hsaco,list) or not hsaco or len(set(hsaco))!=len(hsaco)
                    or not all(re.fullmatch(r"[a-z0-9_]+\.gfx1101\.hsaco",v) for v in hsaco)
                    or not isinstance(syms,list) or not syms or len(set(syms))!=len(syms)
                    or not all(re.fullmatch(r"[A-Za-z0-9_]+",v) for v in syms)
                    or not re.fullmatch(r"STRATA_[A-Z0-9_]+",row["enable_env"])
                    or not re.fullmatch(r"STRATA_[A-Z0-9_]+",row["cuda_enable_env"])):
                return {}
            result[w]=row;names.add(name)
        return result
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return {}


def standalone_defines(values):
    """Same explicit native options regardless of which fixture called first."""
    result=[]
    for key in ("STRATA_BUILD_OFFLINE_HSACO","STRATA_KFD_ENABLE_CUDA_SM86"):
        if key in values:
            if values[key] not in ("ON","OFF"):raise ValueError(f"unexpected standalone cache option {key}")
            result.append(f"{key}={values[key]}")
    return result
