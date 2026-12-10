# Rocket Land 3D - Reinforcement Learning

A six-degree-of-freedom booster landing simulator with a trained neural pilot, physical foot contacts, and an interactive 3D flight monitor. The booster starts high and off-centre, stabilizes, returns to the pad and brakes while descending, then settles on four legs with its engine off.

**Latest result: 59/60 distant landings and 30/30 inbound landings. All 90 flights recorded zero upward motion before first contact.** One distant flight failed on post-contact rise. These finite simulator tests do not guarantee every random start will succeed.

![Descending neural pilot on the landing pad](media/descent-v3-landed.png)

> **Training method:** the included checkpoint uses demonstration-assisted learning and dataset aggregation, implemented with a Stable-Baselines3 PPO policy. It was **not trained from scratch using PPO rewards alone**. Optional PPO fine-tuning is implemented, but no PPO updates were applied to the shipped checkpoint. During learned playback, the neural policy directly supplies all four controls, without a teacher fallback.

## Quick start

Benchmarks used **Python 3.11 on Windows with CPU PyTorch**. A discrete GPU is unnecessary: the viewer projects MuJoCo geometry in software with Pygame.

```powershell
git clone https://github.com/arpbiswas04-coder/Rocket-Land-3D-Reinforcement-Learning.git
cd Rocket-Land-3D-Reinforcement-Learning
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\LaunchLanding3D.cmd
```

Alternatively, run `Setup.cmd`, then `LaunchLanding3D.cmd`. Setup creates `.venv`, installs dependencies from the normal package index and runs tests; the commands above explicitly install CPU PyTorch first. The checkpoint is included, so watching needs no training. Load serialized model archives only from sources you trust.

On other platforms, create and activate a virtual environment, install `requirements.txt`, and use `python play.py`. Non-Windows platforms have not been validated. [requirements-tested.txt](requirements-tested.txt) records exact direct dependencies used for the benchmarks; it is not a complete transitive lock.

`run.cmd` prefers `.venv`; an optional local `.python-path` file can point to an existing environment. This machine-specific override is ignored by Git and is not distributed.

## Viewer controls

| Input | Action |
|---|---|
| Left drag / right drag | Orbit / pan |
| Wheel | Zoom |
| B / T / F | Follow booster / focus pad / fit scene |
| 1 / 2 / 3 | Perspective / side / top |
| Space | Pause / resume |
| N / R | New random flight / retry the same seed |
| Esc | Exit |

A new launch selects a random seed unless `--seed` is supplied. Each completed episode is held for three seconds before advancing to the next seed. **Watching does not train the pilot.** Reopen an older viewer after updating models or code.

The compact monitor shows altitude, pad offset, vertical speed, tilt, contacts, support time and one engine throttle. The thrust compass displays world thrust direction and gimbal angle; grey means engine off.

## What we built

1. Replaced the previous tower-catching concept with a circular landing pad and four physical landing feet.
2. Implemented six-degree-of-freedom flight, gravity, engine response lag, gimbal steering and contact physics.
3. Trained a neural pilot from teacher examples, then added states visited by the learned pilot through dataset aggregation.
4. Expanded from near-pad starts to distant, randomized approaches with drift, tilt and rotation.
5. Fixed climb-back behavior with substep descent checks, downward teacher targets, vertical-state augmentation and input conditioning.
6. Retained raw evaluation outcomes and checkpoint provenance rather than relying on a successful demo alone.

## Results and evidence

| Final test | Seeds | Safe landings | Free-flight upward travel |
|---|---|---:|---:|
| Distant | 98000-98059 | **59/60 (98.3%)** | **0 m in all 60** |
| Inbound | 99000-99029 | **30/30 (100%)** | **0 m in all 30** |
| Combined | Separate from selection | **89/90 (98.9%)** | **0 m in all 90** |

Peak free-flight upward speed was also zero. The distant failure exceeded the 2 cm post-contact rise threshold. Contact rebound is measured separately from free flight.

- [Distant raw results](benchmarks/distant.json), [inbound raw results](benchmarks/inbound.json)
- [Extra validation: 20/20 distant](benchmarks/extra-validation.json), seeds 30000-30019
- [Previous v2 baseline under the strict objective](benchmarks/baseline-v2.json): 5/10 distant successes, four free-flight rises, one post-contact rise
- [Selected model, method and SHA-256](models/descent-manifest.json)

Selection used seeds 20000-20009 per stage: the shipped checkpoint scored 39/40, followed by 20/20 in extra distant validation. Final test seeds were used after selection. Historical v1/v2 rates allowed climb-backs and are not directly comparable to the final descent objective.

## How much did we train?

An **episode** is one simulated rollout from reset to termination or timeout. An **example** is a state/action label. Augmentation adds hypothetical examples without running new episodes. An **epoch** is one pass over the accumulated example dataset.

| Run | Stages | Episodes/stage/round | Rounds | Collection episodes | Epochs/round |
|---|---:|---:|---:|---:|---:|
| Landing v1 | 3 | 12 | 4 | 144 | 35 |
| Distant v2 | 4 | 16 | 4 | 256 | 30 |
| Descent v3 experiment | 4 | 12 | 3 | 144 | 30 |
| Conditioned descent v3 | 4 | 16 | 3 | 192 | 40 |
| **Total completed** | | | | **736** | |

These counts exclude evaluation episodes and the earlier tower-catching project. The final run accumulated 196,603 examples after three rounds. **The shipped checkpoint was selected after round index 1, the second round: 128 collection episodes in that run and 130,002 accumulated examples.** Later training did not improve selection validation.

The retained lineage includes 72 v1 rollouts, 128 v2 rollouts and 128 final-run rollouts: **328 collection rollouts contributed to selected ancestors**. This differs from the 736 total development rollouts; the unconditioned v3 experiment is not an ancestor. Audit the counts in [training-summary.json](benchmarks/training-summary.json) and the original [run configurations and histories](benchmarks/history).

## Architecture and flowcharts

```mermaid
flowchart LR
    S[MuJoCo state] --> O[23-value observation]
    O --> F[Fixed feature scaling]
    F --> H1[128 units / tanh]
    H1 --> H2[128 units / tanh]
    H2 --> A[4 action means]
    A --> C[Action bounds and actuator dynamics]
    C --> P[8 physics substeps at 240 Hz]
    P --> D[Contact and descent checks]
    D --> S
    S --> V[CPU 3D viewer]
```

```mermaid
flowchart TD
    R[Randomized stage reset] --> T[Teacher labels state]
    T --> U[Optional vertical-state augmentation]
    U --> M[Teacher action first round; mixed teacher and student later]
    M --> E[Environment step]
    E --> Q{Episode finished?}
    Q -- No --> T
    Q -- Yes --> B[Accumulate examples across rounds]
    B --> L[Weighted supervised actor loss]
    L --> X[Deterministic validation]
    X --> K[Keep best checkpoint]
    K --> Z[Independent final evaluation]
```

The actor and value branches each have two 128-unit tanh layers. The actor emits four Gaussian means; the value branch emits a scalar. Deterministic playback uses the means, clipped to action bounds. The shipped supervised run optimizes the actor, not a reward-trained critic. `--ppo-steps` enables actual PPO updates as a separate optional phase.

## Physics and controls

| Parameter | Value |
|---|---|
| Mass / hull | 1,200 kg / 8 m tall, radius 0.62 m |
| Principal inertia | 6515, 6515, 240 kg m^2 |
| Gravity | 9.81 m/s^2 downward |
| Maximum thrust / application point | 24,000 N / body (0, 0, -3.8) m |
| Gimbals / slew limit | +/-12 degrees per axis / 1.5 rad/s |
| Throttle lag | 0.12 s time constant |
| Yaw torque | +/-400 N m |
| Physics / decisions | 240 Hz / 30 Hz |
| Pad radius / top height | 9 m / z = 0.2 m |
| Supported centre height | z = 5.25 m |

Actions in [-1, 1] control throttle, two gimbals and yaw torque. Throttle maps to [0, 1]. The normalized body thrust direction is rotated into world coordinates. Applying force below the centre of mass creates steering torque. MuJoCo handles integration, gravity, collision response and friction.

The 23 observations contain relative position (3), scaled velocity (3), world body-up direction (3), body angular velocity (3), throttle (1), gimbals (2), foot contacts (4), support timer (1), and tanh near-field position (3). Full yaw and descent-tracker history are not explicitly observed; this is not the complete simulator state.

| Stage | Initial clearance | Horizontal start |
|---|---|---|
| touchdown | 1-4 m | X/Y independently within +/-0.3 m |
| approach | 6-18 m | X/Y independently within +/-3 m |
| inbound | 25-45 m | X/Y independently within +/-8 m |
| distant (default) | 65-115 m | Radius 20-45 m, any bearing |

Distant drift is +/-2 m/s per horizontal axis; descent speed is 2-6 m/s. Initial roll/pitch are each within +/-0.14 rad, yaw within +/-0.10 rad, and angular velocity within +/-0.04 rad/s per axis. A distant flight has 90 seconds; other stages have 45 seconds.

### Success and failure

Success requires all four feet on the pad, linear speed below 0.12 m/s, angular speed below 0.08 rad/s, tilt below 0.08 rad, and thrust below 5% of weight, continuously for **1.5 s**.

Failures include hard contact above 2 m/s total incoming speed, body/off-pad collision, tipping, leaving the bounds, timeout, and these descent violations:

- Before contact: rising more than **1 mm** above the lowest previously reached centre height.
- After contact: rising more than **2 cm** above the lowest post-contact centre height, allowing only small compression/rebound.

These checks run every physics substep and terminate failed episodes. They **do not clamp height or velocity to fake descent**. Upward thrust and upward acceleration are necessary for braking; the rule prohibits upward travel, not braking a downward-moving booster.

## Training, evaluation and tests

Run commands from the repository root. Substitute your environment's Python for `run.cmd` on other platforms.

```powershell
# Reproduce the recorded final tests
.\run.cmd evaluate.py --model models/descent.zip --stage distant --episodes 60 --seed 98000 --output reports/distant.json
.\run.cmd evaluate.py --model models/descent.zip --stage inbound --episodes 30 --seed 99000 --output reports/inbound.json

# New seeds
.\run.cmd evaluate.py --model models/descent.zip --stage distant --episodes 30 --seed 101000 --output reports/new-test.json

# Continue supervised training
.\run.cmd train.py --output runs/my-descent --resume models/descent.zip --episodes 16 --rounds 3 --epochs 40 --augment-descent --condition-inputs

# Fresh actor: a comparable experiment, not a bit-identical history replay
.\run.cmd train.py --output runs/from-scratch --episodes 20 --rounds 4 --epochs 40 --augment-descent --condition-inputs

# Optional PPO phase
.\run.cmd train.py --output runs/ppo-test --resume models/descent.zip --episodes 12 --rounds 1 --ppo-steps 20000 --augment-descent --condition-inputs

# Playback, reference controller and snapshot
.\run.cmd play.py --model runs/my-descent/best_model.zip --seed 98000
.\LaunchReference3D.cmd
.\run.cmd play.py --seed 98000 --snapshot media/my-frame.png --snapshot-step 900
.\run.cmd -m unittest discover -s tests -v
```

Training refuses an existing output directory and writes source snapshots, configuration, round checkpoints, validation histories and `best_model.zip`. Selection prioritizes the hardest requested stage, then total successes; ties retain the earlier model. Bundled weights are not overwritten. New raw runs and reports are ignored by Git.

Eight tests cover supported engine-off landing, hard impact, off-pad landing, hover rejection, deterministic reset and invalid actions, distant start coverage, upward-flight rejection without clamping, and post-contact relaunch rejection.

## Repository layout

```text
landing/                 Environment, teacher, features, viewer and scene XML
play.py                  Interactive playback and snapshots
train.py                 Demonstration learning, aggregation and optional PPO
evaluate.py              Deterministic evaluation and JSON metrics
models/                  Selected checkpoint and provenance only
benchmarks/              Final evidence, baseline and training histories
tests/                   Physics and descent tests
media/                   Selected simulator preview
requirements*.txt        Runtime and tested dependencies
*.cmd                    Windows setup, launch and training helpers
```

The original working machine retains an ignored `archive/` of superseded experiments, checkpoints and previews. It is not uploaded. Caches, environments, local configuration, credentials and scratch files are excluded.

## Limitations and reproducibility

This is a generic educational simulator, not a scale Falcon 9, a SpaceX product or real flight software. Mass is constant; legs are fixed and deployed. There is one effective engine and simplified yaw torque, with no fuel depletion, aerodynamics, wind, sensor noise, structural damage or deployment mechanism.

The pilot uses selected numeric state features rather than images. It is not recurrent and does not explicitly observe full yaw or rise history. The CPU renderer uses painter sorting rather than a depth buffer, so some viewing angles can show visual ordering artifacts without affecting physics.

The included artifact can be verified by its hash and evaluation seeds. Bit-identical retraining is not promised: objectives evolved, historical weights are not distributed, and numerical library versions can differ. Current code supports new comparable experiments and fine-tuning from the included checkpoint.

## References

- [MuJoCo computation and contact dynamics](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [Gymnasium environment API](https://gymnasium.farama.org/api/env/)

Project-specific values and results come from this repository's source and benchmarks. The viewer and initial controller design were adapted from the earlier local Rocket Catch 3D project.
