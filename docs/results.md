# Benchmark and Ablation Results

The released configuration is the unbudgeted pooled $9\times 9$ PAGE method. Values are success rates over the stated evaluation set.

## RoboTwin 2.0 with $\pi_{0.5}$

Official vanilla entries are from the RoboTwin 2.0 Co-train leaderboard (50 clean demos/task). Local vanilla entries are matched same-protocol evaluations of the frozen checkpoint (100 C2C / 50 C2R trials, except 50/50 C2C on `lift_pot`).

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

## VLA-Arena

Official vanilla scores are published in the VLA-Arena paper (Tables 2, 7, and 9). Local vanilla and PAGE use 30 episodes per task across 3 evaluator seeds (150 episodes per condition).

| Frozen backbone | Official vanilla L0 | Official vanilla L1 | Local vanilla L0 | Local vanilla L1 | PAGE L0 | PAGE L1 |
|---|---:|---:|---:|---:|---:|---:|
| $\pi_{0.5}$ | 88% | 16% | 88% | 6% | 88% | **34%** |
| OpenVLA-OFT | 99% | 13% | 96% | 14% | 96% | **34%** |
| **Mean** | **93.5%** | **14.5%** | **92.0%** | **10.0%** | **92.0%** | **34.0%** |

## AgileX Cobot Magic physical evaluation

Sequential three-bowl stacking ($N=25$ trials per condition, matched object and distractor placements).

| Condition | Frozen vanilla | PAGE | $\Delta$ |
|---|---:|---:|---:|
| In-domain (Clean) | 25/25 (100%) | 25/25 (100%) | +0% |
| Scene generalization (Visual interference) | 14/25 (56%) | 20/25 (80%) | **+24%** |

## Deployment overhead (VLA-Arena OpenVLA-OFT)

Measured on seed 7 (50 episodes per suite, 5 tasks) using our bit-exact image-backed reference store and overlapped pinned-host streaming. Steady-state latency and GPU allocation exclude each episode's first request; one-time cold task load is `6.09–6.11 s`.

| Suite | Method | Avg latency (ms) | Avg GPU alloc (GiB) | 5-Task disk (MiB) |
|---|---|---:|---:|---:|
| L0 (Clean) | Vanilla | 106.06 | 15.44 | — |
| L0 (Clean) | PAGE | **107.99** | **16.42** | **158.07** |
| L1 (StaticDistractors) | Vanilla | 107.31 | 15.44 | — |
| L1 (StaticDistractors) | PAGE | **108.01** | **16.42** | **158.07** |

## Component ablations (RoboTwin 2.0, $\pi_{0.5}$, C2R)

### Proprioceptive indexing ablation (7 tasks, 50 trials/task)

All PAGE variants share the exact same $9\times 9$ gate, $3\times 3$ max pooling, state-cluster routing, and PAR contraction.

| Task | Local vanilla | Shuffled-state retrieval | Pose-matched retrieval (Ours) | $\Delta$ (Pose vs. Shuffled) |
|---|---:|---:|---:|---:|
| `lift_pot` | 38% | 54% | 52% | -2% |
| `beat_block_hammer` | 12% | 26% | **38%** | +12% |
| `rotate_qrcode` | 20% | 52% | **58%** | +6% |
| `handover_mic` | 8% | 32% | **42%** | +10% |
| `stack_blocks_two` | 44% | 52% | **64%** | +12% |
| `move_can_pot` | 12% | 28% | **36%** | +8% |
| `place_object_basket` | 42% | 56% | **62%** | +6% |
| **Mean (7 Tasks)** | **25.1%** | **42.9%** | **50.3%** | **+7.4%** |

### PAR adaptive contraction vs. fixed-strength and hard replacement (3 tasks, 50 trials/task)

| Task | Local vanilla | Fixed ($w_i=0.5$) | Hard replacement ($w_i=0$) | PAR (Adaptive) | $\Delta$ (PAR vs. Hard) |
|---|---:|---:|---:|---:|---:|
| `rotate_qrcode` | 20% | 42% | 46% | **58%** | +12% |
| `stack_blocks_two` | 44% | 64% | 46% | **64%** | +18% |
| `place_object_basket` | 42% | 62% | 62% | **62%** | 0% |
| **3-Task Mean** | **35.3%** | **56.0%** | **51.3%** | **61.3%** | **+10.0%** |

### Seven-task held-out clean-reference recovery

Across 30 archived C2R requests per task (210 total), all 7 tasks fit feature-space assets exclusively on episodes 1–44 and are evaluated against a library-held-out clean reference from episodes 45–49. All **210/210 (100%)** requests move closer to the held-out clean reference after PAGE editing, with per-task median $\ell_2$ distance reductions ranging from `8.61` (`handover_mic`) to `14.88` (`place_object_basket`).
