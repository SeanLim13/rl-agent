import gymnasium as gym
import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ENV_NAME

def run_random_baseline(episodes=100):
    env = gym.make(ENV_NAME)

    rewards = []

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        rewards.append(total_reward)

    env.close()

    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)

    print(f"Random Policy Mean Reward: {mean_reward:.2f}")
    print(f"Random Policy Std Dev: {std_reward:.2f}")

    # Save results
    df = pd.DataFrame({
        "episode": list(range(episodes)),
        "reward": rewards
    })
    df.to_csv("analysis/random_baseline.csv", index=False)

    return mean_reward, std_reward


if __name__ == "__main__":
    run_random_baseline()