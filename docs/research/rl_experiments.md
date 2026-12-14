# TinyDoodle Reinforcement Learning Experiments

## Experiment TD-RL-001

### Version
TinyDoodle V0.3

### Objective
Evaluate whether REINFORCE-based latent policy
optimization improves the reward of doodle
motion sequences.

### Models
- Baseline: Conditional VAE
- Experimental: CVAE + REINFORCE policy

### Evaluation
- Total samples: 600
- Actions: 6
- Samples per action: 100
- Evaluation seed: 2026

### Results

| Action | CVAE | RL |
|---|---:|---:|
| Stand | 0.9502 | 0.9689 |
| Walk | 0.9459 | 0.9618 |
| Run | 0.8990 | 0.9539 |
| Jump | 0.9476 | 0.9568 |
| Wave | 0.5183 | 0.5206 |
| Look around | 0.6496 | 0.6525 |

### Overall Results

Baseline reward: 0.8184

RL reward: 0.8357

Absolute improvement: +0.0173

Relative improvement: +2.11%

### Findings

1. RL improved the mean heuristic reward.
2. Running showed the largest relative improvement.
3. Waving and looking around showed minimal gains.
4. Visual quality improvement remains unverified.

### Limitations

- Synthetic training dataset.
- Hand-designed reward functions.
- Single reported evaluation run.
- No independent visual-quality assessment.
- No statistical significance testing.
- No multi-seed comparison.
- Baseline and RL samples were generated
  independently rather than paired.
- The evaluation uses the training reward function.

### Next Experiments

1. Independent motion-quality metrics.
2. Multi-seed evaluation.
3. Reward-function ablation.
4. Diversity and temporal consistency tests.
5. CPU latency and memory benchmarks.