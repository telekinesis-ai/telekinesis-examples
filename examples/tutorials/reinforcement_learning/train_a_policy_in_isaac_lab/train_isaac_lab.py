"""
Train a PPO policy on an Isaac Lab task with RLBotics, then export it to ONNX.

Run:
    python train_isaac_lab.py config.yaml
"""

import sys
from pathlib import Path

import yaml
from telekinesis.rlbotics.config import OnPolicyRunnerConfig
from telekinesis.rlbotics.envs.isaaclab_env import IsaacLabVecEnv, shutdown_simulator
from telekinesis.rlbotics.runner import OnPolicyRunner


def main():
    """Train on the task the config file names, then export the best policy."""

    # =========================== Load the Config ================================
    config = yaml.safe_load(Path(sys.argv[1]).read_text())
    env_cfg = config["env"]
    runner_cfg = OnPolicyRunnerConfig.from_dict(config["runner"])

    # =========================== Create the Environment =========================
    # num_envs copies of the task, stepped together, rendering frames only to record videos.
    # Isaac Lab only: this also starts Isaac Sim, without a window when headless is true.
    env = IsaacLabVecEnv(
        task=env_cfg["id"],
        num_envs=env_cfg["num_envs"],
        device=env_cfg["device"],
        headless=env_cfg["headless"],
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
        # Isaac Lab only: Isaac Sim keeps running after the environment closes, so stop it too.
        shutdown_simulator()


if __name__ == "__main__":
    main()
