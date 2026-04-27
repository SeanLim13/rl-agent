import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing import event_accumulator

from config import LOG_DIR, SMOOTH_WINDOW


def load_rewards(log_dirs):
    all_rewards = []

    for path in log_dirs:
        ea = event_accumulator.EventAccumulator(path)
        ea.Reload()

        # 🔍 Debug: print available scalar tags
        tags = ea.Tags()['scalars']
        print(f"\nAvailable tags in {path}:")
        print(tags)

        # Try possible reward keys
        possible_keys = [
            'eval/mean_reward',
            'eval/mean_ep_reward',
            'rollout/ep_rew_mean'
        ]

        reward_key = None
        for key in possible_keys:
            if key in tags:
                reward_key = key
                break

        if reward_key is None:
            raise ValueError(f"No valid reward key found in {path}")

        print(f"Using key: {reward_key}")

        rewards = [x.value for x in ea.Scalars(reward_key)]
        all_rewards.append(rewards)

    return np.array(all_rewards)


def smooth(data, window=50):
    return np.convolve(data, np.ones(window)/window, mode='valid')

def get_event_paths(base_dir):
    paths = []
    for seed_dir in os.listdir(base_dir):
        full_seed_path = os.path.join(base_dir, seed_dir)

        if os.path.isdir(full_seed_path):
            for subdir in os.listdir(full_seed_path):
                sub_path = os.path.join(full_seed_path, subdir)

                # Look for TensorBoard event files
                if os.path.isdir(sub_path) and any(
                    "events.out.tfevents" in f for f in os.listdir(sub_path)
                ):
                    paths.append(sub_path)

    return paths


def plot():
    dqn_paths = get_event_paths("./logs/DQN_best")
    ppo_paths = get_event_paths("./logs/PPO_best")

    dqn_data = load_rewards(dqn_paths)
    ppo_data = load_rewards(ppo_paths)

    # Align lengths
    min_len = min(dqn_data.shape[1], ppo_data.shape[1])
    dqn_data = dqn_data[:, :min_len]
    ppo_data = ppo_data[:, :min_len]

    # Mean & std
    dqn_mean = dqn_data.mean(axis=0)
    dqn_std = dqn_data.std(axis=0)

    ppo_mean = ppo_data.mean(axis=0)
    ppo_std = ppo_data.std(axis=0)

    x = np.arange(len(dqn_mean))

    # Plot
    plt.figure(figsize=(10, 6))

    plt.plot(x, dqn_mean, label="DQN")
    plt.fill_between(x, dqn_mean - dqn_std, dqn_mean + dqn_std, alpha=0.2)

    plt.plot(x, ppo_mean, label="PPO")
    plt.fill_between(x, ppo_mean - ppo_std, ppo_mean + ppo_std, alpha=0.2)

    plt.xlabel("Evaluation Step")
    plt.ylabel("Mean Reward")
    plt.title("DQN vs PPO Performance Comparison")

    plt.legend()
    plt.grid()

    # Save figures
    os.makedirs("analysis", exist_ok=True)
    plt.savefig("analysis/dqn_vs_ppo.pdf")
    plt.savefig("analysis/dqn_vs_ppo.svg")

    plt.show()


if __name__ == "__main__":
    plot()