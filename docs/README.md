# Strata guides

**New here? Start with [Install Strata](INSTALL.md).** Download the one installer for your system (Windows, Linux or Mac), or install the Terminal with one line. Both use released engine packages. This documentation is for version 0.2.24.

## RX 7800 XT + RTX 3060 2-GPU branch (`rx7800xt-opt`)

> **Authoritative SSOT:** Read [`AGENTS.md`](../AGENTS.md) first (Ubuntu 24.04.5 LTS ONLY · RX 7800 XT 16 GB `gfx1101` headless `15,872 MiB` + RTX 3060 12 GB `sm_86` OCuLink Gen3 x4 `--gpu2` = 28 GB 2-GPU hetero · `ΔKLD <= 0.005` / hard cap `0.006` · zero frozen engine paths).

### Getting started
- [Repository README and headline measurements](../README.md)
- [Current priorities and next actions](NEXT_ACTION.md)
- [Desktop app quickstart for Ubuntu (JA)](DESKTOP_APP_RX7800XT_QUICKSTART_JA.md)

### Measured results
- [Measured ledger (RX 7800 XT results and dead ends)](RX7800XT_MEASURED_LEDGER.md)
- [Swift long-context paired A/B suite](SWIFT_LONG_AB.md)
- [Swift Q4Lite paired A/B suite](SWIFT_Q4LITE_AB.md)

### Design and research
- [Primary performance and quality specification](research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
- [Architecture experiment protocol](ARCHITECTURE_EXPERIMENT_PROTOCOL.md)
- [Glimmer ports 36–47 design](research/RX7800XT_GLIMMER_PORTS_36_47.md)
- [Glimmer ports 01–35 review](research/RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md)

### Runbooks
- [Single-GPU native KFD guide](KFD_RX7800XT.md)
- [KFD 2-GPU relay](KFD_2GPU_RELAY.md)
- [iGPU headless Linux guide](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md)
- [NVMe SSD KV cache guide (JA)](KV_DISK_RX7800XT_GUIDE_JA.md)
- [Linux cold-start playbook](AGY_LINUX_COLDSTART_PLAYBOOK.md)
- [ROCm 10.2 verification runbook](AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md)

### Historical status indexes
- [2026-12-22 master index and status ledger](RX7800XT_MASTER_INDEX.md)

## Use Strata

| I want to… | Guide |
| --- | --- |
| Install or update | [Desktop app and Terminal](INSTALL.md) |
| Choose a model and check memory | [Models and quantizations](MODELS.md) |
| See which model runs on which hardware | [Model and hardware table](CAPABILITIES.md) |
| Start from the command line | [Terminal launch](TERMINAL_LAUNCH.md) |
| Connect a coding tool | [Tool connections](TERMINAL_LAUNCH.md#connect-your-apps-strata-connect) |
| Fix an install or startup problem | [Troubleshooting](TROUBLESHOOTING.md) |
| Check privacy, downloads and network access | [Safety and privacy](SAFETY.md) |

## Hardware

Use the guide for your GPU and operating system. Model and feature support can differ between backends.

| Hardware | Guide |
| --- | --- |
| NVIDIA RTX 20 / 30 / 40 / 50 | [Install](INSTALL.md#what-you-need) |
| AMD Radeon (RX and AI PRO R9700) | [AMD / HIP](AMD_HIP.md) |
| AMD Ryzen AI Max / Strix Halo | [Strix Halo](STRIX_HALO.md), [on Windows](STRIX_HALO_WINDOWS.md) |
| Intel Arc on Linux | [Intel Arc](INTEL_ARC.md) |
| Apple Silicon | [Mac / Metal](MAC.md) |
| More than one GPU | [Multiple GPUs](MULTI_GPU.md) |
| Two cards: one reads the prompt, one makes the answer (opt-in) | [Split serving](SPLIT_SERVE.md) |
| Older GPUs | [Experimental hardware](OLDER_GPUS.md) |

## Developers and contributors

- [Build or run from a source checkout](SOURCE_INSTALL.md)
- [Docker](DOCKER.md)
- [Contribution rules](../.github/CONTRIBUTING.md)
- [Community benchmarks](COMMUNITY_BENCHMARKS.md) and the [standard benchmark protocol](BENCHMARK_PROTOCOL.md)
- [How the engine works](HOW_IT_WORKS.md), [technical reference](DETAILS.md) and [Terminal reference](TERMINAL.md)
- [KVA: approximate prompt processing for the late layers (experimental, opt-in)](KVA.md)
- [App development](../app/host/README.md) and [packaging](../tools/packaging/README.md)

## AI tools and media

- [Install for a user](AI_SETUP.md)
- [Verified facts, model availability and API reference](AI_REFERENCE.md)
- [Articles and videos](MEDIA_KIT.md)
- [Repository instructions for agents](../AGENTS.md)

## Which instructions apply?

`strata launch` belongs to the installed Terminal. `START-HERE.bat`, `SETUP.bat`, `UPDATE.bat` and `setup.sh`
belong to a **source checkout**. Raw engine commands are a third interface. Their flags are not interchangeable:
Terminal launch uses `--gpu` and `--vision on|off`; source setup uses `--gpus` and `--vision yes|no`.

Release notes, design proposals and benchmark reports describe their named versions and machines. They remain
available as historical evidence; use the guides above for a new installation. A published result on one GPU
does not establish support or speed on every GPU.

## Writing a guide page

- Installation steps live in [INSTALL.md](INSTALL.md), source steps in [SOURCE_INSTALL.md](SOURCE_INSTALL.md). The public READMEs stay short.
- Check command examples against the parser and filenames against the release assets.
- A guide describes the current release. Version history, fixed bugs and superseded settings go in a closing
  **History / older measurements** section, in `docs/bench-results`, or in the release notes. Do not mix them into instructions.

Every guide page has this shape:

| Part | Content |
| --- | --- |
| Title | `# Name of the task or topic` |
| Purpose | One to three lines: what the page is for and who it is for |
| Quick start or Steps | The shortest working path, commands in code blocks |
| Details | `##` sections; option and flag lists as tables; short paragraphs |
| History / older measurements | Optional, last. Dated numbers only |

Label every measurement the same way, directly above the number or table:

> **Measured on:** hardware (GPU, CPU, RAM), model or set, Strata version, workload.
