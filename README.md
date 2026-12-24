# dory2-radiance

A plugin that runs [NVIDIA Nemotron-Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
on the [Radiance](https://codeberg.org/StillDeadcode/radiance) inference server. This is an unofficial community
project, not affiliated with or endorsed by NVIDIA or the Radiance project.

**Converted models and prebuilt plugin files:** [hbirchall/Dory2.0-4B-Radiance](https://huggingface.co/hbirchall/Dory2.0-4B-Radiance),
which also has the quality and speed measurements.

| File | What it is |
|---|---|
| `plugin/dory2.cpp` | The architecture: input block, shared block run 1 to 4 times, output block |
| `plugin/dory_kernels.hip` | GPU kernels, including the gated DeltaProduct recurrence with rollback for speculative drafts |
| `plugin/prep.py` | Folds the loop conditioning network into tables before conversion |
| `plugin/build.sh` | Build script |
| `recipes/` | `rad-convert` recipes for the two quantised versions |

Built for Radiance 2.12.x (plugin ABI 52) and gfx1201, and tested on one Radeon AI PRO R9700. Another Radiance ABI needs a
rebuild; other GPUs are untested.

## Build

Needs ROCm 7.2 (hip-dev, rocm-llvm, rocm-device-libs), g++-14 and Radiance's plugin headers.

```sh
RADIANCE_INCLUDE=<dir holding rad_abi.h and arch/> plugin/build.sh out
```

Put `out` first on `RADIANCE_HOME`:

```
RADIANCE_HOME=<out>:/opt/radiance/share/radiance
```

## Serve

```yaml
models:
  dory-2-4b:
    model: /models/dory2-4b-iq4r-l.rad
    tp: 1
    plugin-options: {dory2: {loops: 4}}
    kv-cache-dtype: i8
    spec-ngram: 6
```

| Plugin option | Default | Meaning |
|---|---|---|
| `loops` | 4 | Times the shared block runs, 1 to 4. Fewer is faster and less accurate |
| `self-draft` | 0 | Tokens a step the model drafts for itself with one loop. Use with `num-speculative-tokens` and `draft-coupling: on`, not `spec-ngram` |

**Limits:** one GPU; KV cache `bf16` or `i8`; at most 6 drafts a step. The loop count is set per served model, not per request.

## Licence

[OpenMDW-1.1](https://openmdw.ai/license/1-1/), the same terms as NVIDIA's release. See `LICENSE`.
