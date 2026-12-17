# MixedGPU transport provenance

The transport, lifecycle, front session structures, host regression fixtures,
front client and shared hand-off probe were adapted from the MIT-licensed
[civcode/Strata-MixedGPU](https://github.com/civcode/Strata-MixedGPU/tree/9d80eefab5a8d91d5da55d595a4cebd8b4bc9c35/mixed_split)
at commit `9d80eefab5a8d91d5da55d595a4cebd8b4bc9c35`.
See [LICENSE](LICENSE) for the upstream license and copyright notice.

No external process is started merely by building the transport. The front
worker is selected explicitly by the integrator. The socket is an inherited
local socketpair (not a network listener); GPU runtime pointers are not passed
between processes.
