"""
Run an exported RLBotics policy on Pendulum-v1, with no PyTorch and no training code.

Run:
    python run_policy.py logs/gymnasium_ppo/<run>/policy.onnx
"""

import sys

import gymnasium as gym
from telekinesis.rlbotics.policy import Policy


def main():
    """Load the policy, run three episodes in a window and print the return of each."""

    # =========================== Load the Policy ================================
    # The file holds the observation normalization and action scaling it trained with.
    policy = Policy(sys.argv[1])
    print(f"Loaded the policy: observation size {policy.obs_dim}, action size {policy.num_actions}")

    # =========================== Create the Environment =========================
    env = gym.make("Pendulum-v1", render_mode="human")

    try:
        for episode in range(3):
            # =========================== Run One Episode ================================
            obs, _ = env.reset(seed=episode)
            episode_return = 0.0
            done = False
            while not done:
                # A raw observation goes in; an action in the task's range comes out.
                action = policy.get_action(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_return += reward
                done = terminated or truncated
            print(f"Episode {episode}: return {episode_return:.1f}")
    finally:
        # =========================== Close the Environment ==========================
        env.close()


if __name__ == "__main__":
    main()
