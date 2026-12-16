"""
Train a PPO policy on a Gymnasium task with RLBotics, then export it to ONNX.

Run:
    python train_gymnasium.py config.yaml
"""

import sys
from pathlib import Path

import yaml
from telekinesis.rlbotics.config import OnPolicyRunnerConfig
from telekinesis.rlbotics.envs.gym_env import GymnasiumVecEnv
from telekinesis.rlbotics.runner import OnPolicyRunner


def main():
    """Train on the task the config file names, then export the best policy."""

    # =========================== Load the Config ================================
    config = yaml.safe_load(Path(sys.argv[1]).read_text())
    env_cfg = config["env"]
    runner_cfg = OnPolicyRunnerConfig.from_dict(config["runner"])

    # =========================== Create the Environment =========================
    # num_envs copies of the task, stepped together, rendering frames only to record videos.
    env = GymnasiumVecEnv(
        env_id=env_cfg["id"],
        num_envs=env_cfg["num_envs"],
        device=env_cfg["device"],
        render_mode="rgb_array" if runner_cfg.logger.log_video else None,
    )

    try:
        # =========================== Train the Policy ===============================
        runner = OnPolicyRunner(env=env, runner_cfg=runner_cfg, device=str(env.device))
        runner.learn()

        # =========================== Export the Policy ==============================
        # Exports the best checkpoint of the run, not the policy training ended on.
        policy_path = runner.export()
        print(f"Exported the policy to {policy_path}")
    finally:
        # =========================== Close the Environment ==========================
        env.close()


if __name__ == "__main__":
    main()
