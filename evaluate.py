import argparse
import json
from pathlib import Path
from collections import Counter
from landing import BoosterLanding
from landing.controller import teacher_action


def evaluate(model=None, stage="approach", episodes=30, seed=90000):
    env = BoosterLanding(stage)
    results = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed+i)
        total = 0.
        while True:
            action = teacher_action(env) if model is None else model.predict(obs, deterministic=True)[0]
            obs, reward, done, truncated, info = env.step(action)
            total += reward
            if done or truncated: break
        results.append(dict(seed=seed+i, reward=total, **info))
    env.close()
    successful = [r for r in results if r["is_success"]]
    return dict(stage=stage, controller="reference" if model is None else "neural policy",
                episodes=episodes, successes=sum(r["is_success"] for r in results),
                objective="descending landing v3",
                max_free_rise_m=max(r["max_free_rise_m"] for r in results),
                max_success_free_rise_m=max((r["max_free_rise_m"] for r in successful), default=None),
                max_success_upward_speed_mps=max((r["max_upward_speed_mps"] for r in successful), default=None),
                reasons=dict(Counter(r["reason"] for r in results)), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--stage", choices=BoosterLanding.STAGES, default="approach")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=90000)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    args = parser.parse_args()
    if args.episodes < 1: parser.error("episodes must be positive")
    model = None
    if args.model:
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        model = PPO.load(args.model, device="cpu")
    report = evaluate(model, args.stage, args.episodes, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != "results"}), flush=True)
