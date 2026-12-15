# Qwen4-specific gfx1101 prototypes

These default-off research headers encode a concrete model geometry or
workload budget (Tier B). They are not part of the production engine or
the universal prototype intake. Their static checks still run separately:

```sh
python3 tools/verify_hip_prototypes.py --dir tools/patches/qwen4_specific_prototypes --enforce-tiers --check-syntax
```

The matching `tests/test_hip_proto_*.py` files also exercise their enabled
host code. Passing either check is not proof of GPU parity or speed.
