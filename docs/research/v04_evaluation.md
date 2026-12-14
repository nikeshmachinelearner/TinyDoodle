# TinyDoodle V0.4: Independent Motion Evaluation

## Research Objective

Evaluate whether reinforcement-learning-based latent
optimization improves doodle motion characteristics
relative to the original conditional VAE.

## Research Questions

RQ1: Does RL improve temporal smoothness?

RQ2: Does RL improve limb-length consistency?

RQ3: Does RL preserve or reduce motion diversity?

RQ4: What are the CPU inference requirements?

## Models

Baseline:
TinyDoodle V0.2 Conditional VAE

Experimental:
TinyDoodle V0.3 CVAE + REINFORCE Policy

## Evaluation Configuration

Actions: 6

Samples per action: 100

Evaluation seeds:
42, 123, 2026, 777, 999

Total generated sequences per model: 3000

## Metrics

1. Mean squared acceleration
2. Relative limb-length variation
3. Canvas boundary violation
4. Pairwise motion diversity
5. Action-specific motion diagnostics
6. CPU inference latency
7. Process memory snapshot

## Methodological Limitations

- Synthetic motion data
- Simplified stick-figure representation
- Hand-designed RL reward functions
- No human perceptual evaluation
- No independent action classifier
- Evaluation seeds are not independent training runs
- Inference timing excludes rendering and encoding
- Memory snapshot is not peak memory
- No real mobile-device measurements

## Results

TinyDoodle V0.4 Evaluation
=============================================
Seed 42 | CVAE     | Smoothness: 0.000004 | Limb variation: 0.026979 | Diversity: 1.4486
Seed 42 | CVAE_RL  | Smoothness: 0.000004 | Limb variation: 0.026167 | Diversity: 1.4538
Seed 123 | CVAE     | Smoothness: 0.000004 | Limb variation: 0.026583 | Diversity: 1.4491
Seed 123 | CVAE_RL  | Smoothness: 0.000004 | Limb variation: 0.025930 | Diversity: 1.4546
Seed 2026 | CVAE     | Smoothness: 0.000004 | Limb variation: 0.026510 | Diversity: 1.4463
Seed 2026 | CVAE_RL  | Smoothness: 0.000004 | Limb variation: 0.026163 | Diversity: 1.4545
Seed 777 | CVAE     | Smoothness: 0.000004 | Limb variation: 0.026928 | Diversity: 1.4459
Seed 777 | CVAE_RL  | Smoothness: 0.000004 | Limb variation: 0.026625 | Diversity: 1.4562
Seed 999 | CVAE     | Smoothness: 0.000004 | Limb variation: 0.027009 | Diversity: 1.4521
Seed 999 | CVAE_RL  | Smoothness: 0.000004 | Limb variation: 0.026034 | Diversity: 1.4542

Mean differences (RL - CVAE):
smoothness               : -0.000000
limb_variation           : -0.000618
boundary_violation       : +0.000000
diversity                : +0.006245
horizontal_displacement  : +0.001990
vertical_range           : +0.000082
head_range               : +0.000655
hand_path                : -0.000186

Saved: experiments\v04\benchmark_results.csv
Saved: experiments\v04\summary.json
(.venv) PS D:\tinydoodle> python -m src.evaluation.edge_benchmark

TinyDoodle Edge Benchmark
========================================
Total parameters: 44,820
Mean inference: 1.609 ms
P95 inference: 2.048 ms
Process RAM snapshot: 200.64 MB

Notes:
- Measures policy + decoder only.
- Does not include rendering or MP4 encoding.
- RAM is a snapshot, not measured peak usage.

Pending benchmark execution.

## Conclusion

Pending experimental results.