"""Demonstration-assisted PPO actor training with dataset aggregation.

The saved actor emits all flight controls directly. Optional PPO fine-tuning
is evaluated separately; selection never uses the final held-out test seeds.
"""
import argparse
import json
from datetime import datetime
import shutil
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from landing import BoosterLanding
from landing.controller import teacher_action
from landing.features import condition_policy
from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs")/datetime.now().strftime("landing-%Y%m%d-%H%M%S"))
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per stage per round")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--ppo-steps", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stages", nargs="+", choices=BoosterLanding.STAGES, default=list(BoosterLanding.STAGES))
    parser.add_argument("--augment-descent", action="store_true", help="Label perturbed vertical speed and engine-lag states")
    parser.add_argument("--condition-inputs", action="store_true")
    args = parser.parse_args()
    if args.output.exists(): parser.error("Choose a new output directory")
    if min(args.episodes, args.rounds, args.epochs) < 1 or args.ppo_steps < 0:
        parser.error("Use positive training counts and nonnegative PPO steps")
    args.output.mkdir(parents=True)
    source_dir = args.output/"source"
    source_dir.mkdir()
    root = Path(__file__).resolve().parent
    for relative in ("train.py", "evaluate.py", "landing/env.py", "landing/controller.py", "landing/features.py", "landing/scene.xml"):
        destination = source_dir/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/relative, destination)
    (args.output/"config.json").write_text(json.dumps({**vars(args), "output":str(args.output),
        "resume":str(args.resume) if args.resume else None, "method":"imitation + DAgger; optional PPO", "seed":42}, indent=2))
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    env = BoosterLanding(args.stages[-1])
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, n_epochs=5,
                learning_rate=1e-5, policy_kwargs=dict(net_arch=dict(pi=[128,128], vf=[128,128]), log_std_init=-4), seed=42, device="cpu")
    if args.resume: model = PPO.load(args.resume, env=env, device="cpu")
    if args.condition_inputs: condition_policy(model)
    parameters = list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=.0007)
    xs, ys, history = [], [], []
    def validate():
        reports = [evaluate(model, s, 10, 20000) for s in args.stages]
        # Prioritize the hardest requested stage, then retain easier-stage skill.
        score = (reports[-1]["successes"], sum(r["successes"] for r in reports))
        return reports, score
    baseline, best = validate()
    model.save(args.output/"best_model")
    (args.output/"baseline.json").write_text(json.dumps(baseline, indent=2))
    print(json.dumps(dict(baseline_successes=best)), flush=True)
    for round_index in range(args.rounds):
        observations, targets = [], []
        for stage in args.stages:
            env.stage = stage
            successes = 0
            for episode in range(args.episodes):
                obs, _ = env.reset(seed=1000+round_index*1000+episode)
                while True:
                    target = teacher_action(env)
                    observations.append(obs.copy()); targets.append(target)
                    if args.augment_descent and not env.ever_contact and rng.random() < .35:
                        # Training-only counterfactuals teach braking without overshoot.
                        saved_vz, saved_throttle = env.data.qvel[2], env.throttles.copy()
                        try:
                            for vz in (-.05, -.4, saved_vz+rng.uniform(-2, 2)):
                                env.data.qvel[2] = vz
                                env.throttles[:] = np.clip(saved_throttle+rng.uniform(-.15,.15),0,1)
                                observations.append(env._obs())
                                targets.append(teacher_action(env))
                        finally:
                            env.data.qvel[2] = saved_vz
                            env.throttles[:] = saved_throttle
                    action = target if round_index == 0 or rng.random() < .2 else model.predict(obs, deterministic=True)[0]
                    obs, _, done, truncated, info = env.step(action)
                    if done or truncated:
                        successes += int(info["is_success"])
                        break
            print(json.dumps(dict(round=round_index, stage=stage, collection_successes=successes, episodes=args.episodes)), flush=True)
        xs.extend(observations); ys.extend(targets)
        x, y = torch.tensor(np.asarray(xs)), torch.tensor(np.asarray(ys))
        y = torch.where(y <= -.999, -1.08, torch.where(y >= .999, 1.08, y))
        for _ in range(args.epochs):
            for batch in torch.randperm(len(x)).split(512):
                prediction = model.policy.get_distribution(x[batch]).distribution.mean
                loss = ((prediction-y[batch]).square()*torch.tensor([2., 4., 4., 1.])).mean()
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1)
                optimizer.step()
        reports, score = validate()
        summary = dict(round=round_index, samples=len(x), validation_successes=score[1], validation_episodes=10*len(args.stages),
                       stages=[{k:v for k,v in r.items() if k != "results"} for r in reports])
        print(json.dumps(summary), flush=True)
        history.append(summary)
        model.save(args.output/f"round-{round_index}")
        if score > best:
            best = score
            model.save(args.output/"best_model")
        (args.output/"history.json").write_text(json.dumps(history, indent=2))
    if args.ppo_steps:
        model = PPO.load(args.output/"best_model", env=env, device="cpu")
        env.stage = args.stages[-1]
        model.learn(total_timesteps=args.ppo_steps)
        model.save(args.output/"ppo_candidate")
        reports, score = validate()
        (args.output/"ppo_validation.json").write_text(json.dumps(reports, indent=2))
        if score > best: model.save(args.output/"best_model")
    env.close()
    print(f"Saved selected policy: {args.output/'best_model.zip'}", flush=True)


if __name__ == "__main__": main()
