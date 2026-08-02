"""Render a deterministic GIF from a reported toy checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .env import make_env
from .io import load_ppo_checkpoint, write_json


def render_demo(
    checkpoint: Path,
    scenario: str,
    output: Path,
    *,
    seed: int | None = None,
    max_steps: int = 200,
) -> Path:
    model, payload = load_ppo_checkpoint(checkpoint)
    experiment_config = payload["experiment_config"]
    if seed is None:
        seed = int(experiment_config["evaluation"]["eval_seed_start"])
    env = make_env(
        scenario,
        render_mode="rgb_array",
        perturbations=experiment_config["perturbations"],
        max_episode_steps=int(experiment_config["environment"]["max_episode_steps"]),
    )
    frames: list[Image.Image] = []
    episode_return = 0.0
    action_rms_terms: list[float] = []
    try:
        observation, _ = env.reset(seed=seed)
        for step in range(max_steps):
            frame_array = env.render()
            frame = Image.fromarray(np.asarray(frame_array, dtype=np.uint8)).convert("RGB")
            canvas = Image.new("RGB", (frame.width, frame.height + 48), "white")
            canvas.paste(frame, (0, 48))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (12, 6),
                f"PPO scratch | train seed {payload['seed']} | eval seed {seed}",
                fill="#0F172A",
            )
            draw.text((12, 23), f"{scenario} | step {step:03d}", fill="#334155")
            frames.append(canvas)

            action = model.act(np.asarray(observation), deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            action_rms_terms.extend(np.square(action, dtype=np.float64).flat)
            if terminated or truncated:
                break
    finally:
        env.close()

    if not frames:
        raise RuntimeError("renderer returned no frames")
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=40,
        loop=0,
        optimize=True,
    )
    write_json(
        output.with_suffix(".json"),
        {
            "action_rms": float(np.sqrt(np.mean(action_rms_terms))),
            "checkpoint": checkpoint.name,
            "episode_return": episode_return,
            "frames": len(frames),
            "scenario": scenario,
            "seed": seed,
            "training_seed": int(payload["seed"]),
        },
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario", default="latency")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int, default=200)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = render_demo(
        args.checkpoint,
        args.scenario,
        args.output,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    print(f"Saved demo to {output}")


if __name__ == "__main__":
    main()
