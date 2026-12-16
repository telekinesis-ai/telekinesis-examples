"""
Train a PPO policy on ReachEnv with RLBotics, then export it to ONNX.

Run:
    python train_reach.py config.yaml
"""

import sys
from pathlib import Path

import yaml
from telekinesis.rlbotics.config import OnPolicyRunnerConfig
from telekinesis.rlbotics.envs.base import observation_spec
from telekinesis.rlbotics.runner import OnPolicyRunner

from reach_env import ReachEnv


def main():
    """Train on ReachEnv with the settings in the config file, then export the best policy."""

    # =========================== Load the Config ================================
    config = yaml.safe_load(Path(sys.argv[1]).read_text())
    env_cfg = config["env"]
    runner_cfg = OnPolicyRunnerConfig.from_dict(config["runner"])

    # =========================== Create the Environment =========================
    env = ReachEnv(num_envs=env_cfg["num_envs"], device=env_cfg["device"])
    # The group names printed here are what obs_groups in the config refers to.
    print(f"Observation groups: {observation_spec(env)}, actions: {env.num_actions}")

    # =========================== Train the Policy ===============================
    runner = OnPolicyRunner(env=env, runner_cfg=runner_cfg, device=str(env.device))
    runner.learn()

    # =========================== Export the Policy ==============================
    # Exports the best checkpoint of the run, not the policy training ended on.
    policy_path = runner.export()
    print(f"Exported the policy to {policy_path}")


if __name__ == "__main__":
    main()
