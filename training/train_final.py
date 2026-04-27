import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from config import ENV_NAME, LOG_DIR, TOTAL_TIMESTEPS, SEEDS
from utils.callbacks import get_eval_callback


def make_env(seed):
    def _init():
        env = gym.make(ENV_NAME)
        env.reset(seed=seed)
        return env
    return DummyVecEnv([_init])


# DQN Final
def train_dqn_final():
    lr = 1e-3

    for seed in SEEDS:
        log_path = os.path.join(LOG_DIR, "DQN_best", f"seed_{seed}")
        os.makedirs(log_path, exist_ok=True)

        env = make_env(seed)

        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=lr,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=64,
            target_update_interval=500,
            exploration_fraction=0.1,
            verbose=1,
            tensorboard_log=log_path,
            seed=seed,
        )

        eval_callback = get_eval_callback(log_path)

        print(f"\nTraining FINAL DQN | seed={seed}")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=eval_callback,
        )

        model.save(os.path.join(log_path, "final_model"))

        env.close()


# PPO Final
def train_ppo_final():
    lr = 3e-4
    n_steps = 2048

    for seed in SEEDS:
        log_path = os.path.join(LOG_DIR, "PPO_best", f"seed_{seed}")
        os.makedirs(log_path, exist_ok=True)

        env = make_env(seed)

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=lr,
            n_steps=n_steps,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            tensorboard_log=log_path,
            seed=seed,
        )

        eval_callback = get_eval_callback(log_path)

        print(f"\nTraining FINAL PPO | seed={seed}")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=eval_callback,
        )

        model.save(os.path.join(log_path, "final_model"))

        env.close()


if __name__ == "__main__":
    train_dqn_final()
    train_ppo_final()