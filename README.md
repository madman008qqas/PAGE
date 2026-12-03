<div align="center">

# PAGE: Test-Time Visual Feature Repair from Clean Demonstrations for Frozen VLA Policies

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python >= 3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](pyproject.toml)
[![PyTorch >= 2.1](https://img.shields.io/badge/PyTorch-%3E%3D2.1-ee4c2c.svg)](pyproject.toml)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A%20coming%20soon-red.svg)](#citation)

[Paper](#citation) · [Method](#method-overview) · [Key Results](#key-results) · [Ablations](#key-ablations) · [Quickstart](#quickstart) · [Citation](#citation)

We propose a paradigm for visual robustness in frozen vision-language-action (VLA) policies: reusing clean fine-tuning demonstrations at deployment as references to repair shifted visual features without collecting shifted-scene data or retraining.
**PAGE** (Patch-wise Anomaly-Gated Editing) instantiates this paradigm as a training-free, zero-shot method for frozen VLAs exposing intermediate spatial patch tokens, independent of the action-head design.

**Highlights**

- Training-free inference with frozen policy weights and no shifted-scene calibration
- Clean-only proprioception-indexed memory with no external vision models
- Under 2 ms steady-state latency overhead (`0.7–1.9 ms`), under 1.0 GiB GPU memory overhead, and `158.07 MiB` total 5-task disk footprint (`28.9×` compression)
- Validated across RoboTwin 2.0, VLA-Arena ($\pi_{0.5}$ and OpenVLA-OFT), and physical dual-arm manipulation

</div>

## Release status

- [x] PAGE/PAR operator, clean-only leave-one-out calibration, synthetic example, and unit tests
- [ ] arXiv preprint link, project page, and real-robot comparison videos

## Overview

![PAGE overview](figures/PAGE_figuremain.png)

PAGE retrieves pose-matched clean demonstrations using uncorrupted robot proprioception, isolates anomalous visual patches with spatially tolerant local matching, and softly contracts only gated patches toward the clean feature distribution.

## Key results

### RoboTwin 2.0 with $\pi_{0.5}$

The released configuration is the unbudgeted pooled $9\times 9$ PAGE method. Values are success rates (`demo_clean` / `demo_randomized`).

| Task | Official vanilla C2C | Official vanilla C2R | Local vanilla C2C | Local vanilla C2R | PAGE C2C | PAGE C2R |
|---|---:|---:|---:|---:|---:|---:|
| `lift_pot` | 98% | 35% | 100% | 38% | 97% | **52%** |
| `beat_block_hammer` | 93% | 23% | 85% | 12% | 92% | **38%** |
| `rotate_qrcode` | 90% | 21% | 91% | 20% | 84% | **58%** |
| `handover_mic` | 98% | 6% | 99% | 8% | 99% | **42%** |
| `stack_blocks_two` | 91% | 43% | 93% | 44% | 89% | **64%** |
| `move_can_pot` | 60% | 10% | 59% | 12% | 60% | **36%** |
| `place_object_basket` | 70% | 29% | 68% | 42% | 70% | **62%** |
| **Mean (7 Tasks)** | **85.7%** | **23.9%** | **85.0%** | **25.1%** | **84.4%** | **50.3%** |

PAGE raises mean randomized-scene success by **+26.4%** over the official vanilla baseline (`23.9% -> 50.3%`) and **+25.1%** over the matched local vanilla control (`25.1% -> 50.3%`), while preserving clean-scene success (`84.4%`).

### VLA-Arena

| Frozen backbone | Official vanilla L0 | Official vanilla L1 | Local vanilla L0 | Local vanilla L1 | PAGE L0 | PAGE L1 |
|---|---:|---:|---:|---:|---:|---:|
| $\pi_{0.5}$ | 88% | 16% | 88% | 6% | 88% | **34%** |
| OpenVLA-OFT | 99% | 13% | 96% | 14% | 96% | **34%** |
| **Mean** | **93.5%** | **14.5%** | **92.0%** | **10.0%** | **92.0%** | **34.0%** |

Under static distractors (L1), PAGE reaches **34%** on both policies (**+18%** and **+21%** over official published baselines; **+28%** and **+20%** over matched local vanilla controls) while matching both local clean baselines exactly.

### Physical dual-arm evaluation

On an AgileX Cobot Magic dual-PiPER platform executing sequential three-bowl stacking ($N=25$ trials per condition), PAGE matches the 100% clean baseline and raises success under visual interference from 56% to 80% (**+24%**).

| Condition | Frozen vanilla | PAGE | $\Delta$ |
|---|---:|---:|---:|
| In-domain (Clean) | 25/25 (100%) | 25/25 (100%) | +0% |
| Scene generalization (Visual interference) | 14/25 (56%) | 20/25 (80%) | **+24%** |

![AgileX dual-arm evaluation](figures/PAGE_Figure3_real_robot.png)

### Deployment overhead

Profiled on VLA-Arena OpenVLA-OFT (seed 7, 50 episodes per suite, 5 tasks) with our bit-exact image-backed reference store and overlapped pinned-host streaming:

| Suite | Method | Avg steady-state latency (ms) | Avg GPU alloc (GiB) | 5-Task disk (MiB) |
|---|---|---:|---:|---:|
| L0 (Clean) | Vanilla | 106.06 | 15.44 | — |
| L0 (Clean) | PAGE | **107.99** (+1.93) | **16.42** | **158.07** |
| L1 (StaticDistractors) | Vanilla | 107.31 | 15.44 | — |
| L1 (StaticDistractors) | PAGE | **108.01** (+0.70) | **16.42** | **158.07** |

PAGE adds only **0.7–1.9 ms** per policy step (<1.9% overhead), keeps average GPU memory overhead under **1.0 GiB** (`16.67 GiB` peak), and compresses 5-task deployment storage by **28.9×** to **158.07 MiB** (~31.6 MiB/task) while reconstructing bit-exact FP32 reference banks on task load (`6.09–6.11 s` one-time cold start).

## Key ablations

- **Proprioceptive indexing (all 7 RoboTwin 2.0 tasks, C2R):** Holding the $9\times 9$ gate, $3\times 3$ max pooling, state-cluster routing, and PAR contraction fixed, pose-matched clean retrieval averages **50.3%** vs. **42.9%** for shuffled-state retrieval (**+7.4%** mean, outperforming shuffled on 6/7 tasks) and **25.1%** for local vanilla.
- **PAR adaptive contraction (3 RoboTwin 2.0 tasks, C2R):** Averaged across `rotate_qrcode`, `stack_blocks_two`, and `place_object_basket` (150 trials/operator), PAR achieves **61.3%**, outperforming fixed-strength contraction ($w_i=0.5$, **56.0%**, +5.3%) and hard replacement ($w_i=0$, **51.3%**, +10.0%) with zero per-task regressions.
- **Held-out clean-reference recovery (all 7 RoboTwin 2.0 tasks):** Across 210 archived randomized requests (30/task), **210/210 (100%)** move closer to a library-held-out clean reference built from episodes 45–49, with per-task median $\ell_2$ distance reductions of `8.61–14.88`.

Full tables are in [docs/results.md](docs/results.md).

## Method overview

![Figure 2. PAGE patch gate and PAR adaptive writeback, showing a distractor patch edited and a displaced task-object patch retained.](figures/PAGE_Figure2.png)

PAGE builds a proprioception-indexed feature memory and fits a rank-64 PCA basis from clean demonstrations. Offline leave-one-out calibration uses same-position (1×1) matching and 3×3 max pooling to set thresholds for each state cluster, camera, and patch, with a clean firing-rate target of 1.5%.

- **(A) Patch gate.** At test time, the robot's current proprioceptive state retrieves eight clean reference frames. For each fixed query patch, PAGE finds the smallest normalized PCA-residual distance across the valid 9×9 neighbourhood in each reference frame. It then applies 3×3 max pooling and compares the score with the calibrated threshold. In the figure, a displaced task-object patch finds a nearby clean match and is retained, while the distractor patch exceeds the threshold and is selected for repair.
- **(B) Adaptive writeback.** For a selected patch, Proprioception-Anchored Repair (PAR) moves the observed feature toward the mean of the eight references at the patch's original position. The repair fraction $1-w_i$ increases with the patch's deviation from clean PCA statistics. When the gate is closed, the observed feature passes through unchanged. `repair_mode="hard_replace"` sets $w_i=0$ for ablations.

## Quickstart

```bash
git clone https://github.com/madman008qqas/PAGE.git
cd PAGE
pip install -e .
python examples/minimal_repair.py
pytest
```

For a frozen VLA adapter, provide the policy feature tensor, clean feature bank, current proprioceptive state, and calibrated tensors:

```python
from page import retrieve_k8_bank, patch_intervention_normres_v4

bank, reference, row_ids = retrieve_k8_bank(clean_states, clean_features, query_state, k=8)
repaired, telemetry = patch_intervention_normres_v4(
    query_features, background_mean, reference, basis, eigenvalues, residual_variance,
    thresholds, tau=3.0, residual_mean=residual_mean, residual_scale=residual_scale,
    reference_bank=bank, local_window=9, repair_mode="par",
)
```

## Repository layout

- `src/page/core.py` — exemplar-minimum gate and PAR or hard-replacement writeback
- `src/page/calibration.py` — clean-only PCA fitting and leave-one-out calibration
- `src/page/reference.py` — state-conditioned K8 retrieval
- `configs/example.yaml` — released parameters
- `docs/method.md` — implementation contract
- `docs/results.md` — benchmark and ablation summary
- `examples/minimal_repair.py` — synthetic end-to-end example
- `tests/` — operator tests

The repository contains no private datasets, model checkpoints, rollout logs, or benchmark-specific launchers.

## Citation

```bibtex
@misc{page2026,
  title        = {PAGE: Test-Time Visual Feature Repair from Clean Demonstrations for Frozen VLA Policies},
  author       = {{PAGE authors}},
  year         = {2026},
  howpublished = {arXiv preprint},
  url          = {https://github.com/madman008qqas/PAGE}
}
```

## License

PAGE is released under the MIT License. See [LICENSE](LICENSE).
