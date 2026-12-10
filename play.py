import argparse
from pathlib import Path
import time
import secrets
from landing import BoosterLanding
from landing.viewer import SoftwareViewer
from landing.controller import teacher_action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/descent.zip"))
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--stage", choices=BoosterLanding.STAGES, default="distant")
    parser.add_argument("--seed", type=int, help="Repeat a specific start; omitted means a fresh random start")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--snapshot-step", type=int, default=0)
    args = parser.parse_args()
    if args.seed is None: args.seed = secrets.randbelow(2**31)
    model = None
    if not args.reference:
        if not args.model.exists(): parser.error("Model missing. Run train.py or use --reference.")
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        model = PPO.load(args.model, device="cpu")
    env = BoosterLanding(args.stage)
    viewer = SoftwareViewer(window=not args.snapshot)
    viewer.controller_label = "REFERENCE CONTROLLER" if args.reference else "LEARNED NEURAL PILOT"
    obs, _ = env.reset(seed=args.seed)
    if args.snapshot:
        import pygame
        for _ in range(args.snapshot_step):
            obs, _, done, truncated, _ = env.step(teacher_action(env) if model is None else model.predict(obs, deterministic=True)[0])
            if done or truncated: break
        viewer.draw(env)
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(viewer.surface, str(args.snapshot))
        viewer.close(); env.close()
        return
    paused, running, finished_at = False, True, None
    try:
        while running:
            started = time.perf_counter()
            for command in viewer.events():
                if command == "quit": running = False
                elif command == "pause": paused = not paused
                elif command in ("reset", "new"):
                    if command == "new": args.seed = secrets.randbelow(2**31)
                    obs, _ = env.reset(seed=args.seed)
                    finished_at = None
            if not paused:
                if not env.done:
                    action = teacher_action(env) if model is None else model.predict(obs, deterministic=True)[0]
                    obs, _, done, truncated, info = env.step(action)
                    if done or truncated:
                        print(info, flush=True)
                        finished_at = time.perf_counter()
                elif finished_at is not None and time.perf_counter()-finished_at > 3:
                    args.seed += 1
                    obs, _ = env.reset(seed=args.seed)
                    finished_at = None
            viewer.draw(env, paused)
            time.sleep(max(0, env.DT-(time.perf_counter()-started)))
    finally:
        viewer.close(); env.close()


if __name__ == "__main__": main()
