# TinyDoodle V0.6: Text-to-Doodle Animation

## Research Objective

Investigate whether a lightweight generative
motion model can be integrated into a local
text-to-animation pipeline.

## Architecture

Natural-language prompt
    |
Rule-based scene planner
    |
Character and action assignment
    |
Conditional VAE motion generator
    |
Forward kinematics
    |
Multi-character renderer
    |
MP4 video

## Model

TinyDoodle V0.5 / V0.5.1 CVAE

## Supported Actions

- Stand
- Walk
- Run
- Jump
- Wave
- Look around

## Supported Backgrounds

- Plain
- Park
- Forest
- City

## Initial Constraints

- Maximum five characters
- 10 FPS
- 854x480 output
- 30-frame generated motion clips
- Repeated motion for longer videos
- Rule-based text interpretation

## Research Questions

RQ1:
Can a small generative motion model support
multi-character video generation?

RQ2:
What is the end-to-end CPU generation time?

RQ3:
How does rendering time scale with character count?

RQ4:
How accurately does the scene planner interpret
supported natural-language prompts?

## Evaluation Plan

1. Prompt interpretation accuracy
2. Motion quality
3. Character consistency
4. Rendering latency
5. Peak memory usage
6. End-to-end video generation time

## Limitations

- No general language understanding
- No learned scene generation
- No interaction modeling
- No collision detection
- No smooth transitions between different actions
- Repeated motion sequences
- No speech or sound effects
- No mobile-device testing

## Results

Pending experimental evaluation.