# TinyDoodle

TinyDoodle is an experimental lightweight AI doodle-video
generation project designed for edge computing.

## Mission

Develop a small generative animation model that can run
locally on low-resource laptops and eventually mobile devices.

## Initial Architecture

Text instructions -> Motion model -> Doodle renderer -> MP4

## Technology

- Python
- PyTorch
- NumPy
- OpenCV
- ONNX Runtime (planned)
- Edge AI optimization (planned)

## Research Goals

1. Synthetic motion dataset generation
2. Lightweight neural motion generation
3. Text-conditioned animation
4. Quantization and pruning
5. Low-memory CPU inference
6. Cross-platform deployment

## Current Status

Model Evaluation : RL And CVAE

## TinyDoodle Evaluation
---------------------------
Original CVAE reward: 0.8184
RL policy reward:     0.8357
Reward difference:    +0.0173

Per-action rewards:
stand        | CVAE: 0.9502 | RL: 0.9689
walk         | CVAE: 0.9459 | RL: 0.9618
run          | CVAE: 0.8990 | RL: 0.9539
jump         | CVAE: 0.9476 | RL: 0.9568
wave         | CVAE: 0.5183 | RL: 0.5206
look_around  | CVAE: 0.6496 | RL: 0.6525

checkpoints/tinydoodle_v02.pt 0.1659 MB
checkpoints/tinydoodle_rl_v03.pt 0.0144 MB



## Research Roadmap 
Version	Research milestone
V0.1	Synthetic motion dataset ✅
V0.2	Conditional generative model
V0.3	Reinforcement learning policy
V0.4	Independent evaluation and reward improvement
V0.5	Multi-character motion generation
V0.6	Natural-language scene understanding
V0.7	Model quantization and pruning
V0.8	ONNX CPU inference
V0.9	Low-memory edge deployment
V1.0	Prompt-to-doodle video application
## Author

Nikesh Adhikari