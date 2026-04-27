import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools
import gymnasium as gym

from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

from config import ENV_NAME, LOG_DIR, TOTAL_TIMESTEPS
from utils.callbacks import get_eval_callback


def make_env():
    return DummyVecEnv([lambda: gym.make(ENV_NAME)])


def train_dqn():
    learning_rates = [1e-3, 1e-4]

    for lr in learning_rates:
        log_path = os.path.join(LOG_DIR, "DQN", f"lr_{lr}")
        os.makedirs(log_path, exist_ok=True)

        env = make_env()

        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=lr,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=64,
            tau=1.0,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=500,
            exploration_fraction=0.1,
            verbose=1,
            tensorboard_log=log_path,
        )

        eval_callback = get_eval_callback(log_path)

        print(f"\nTraining DQN with lr={lr}")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=eval_callback,
        )

        model.save(os.path.join(log_path, "final_model"))

        env.close()


if __name__ == "__main__":
    train_dqn()