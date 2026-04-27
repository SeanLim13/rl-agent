import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from config import ENV_NAME, LOG_DIR, TOTAL_TIMESTEPS
from utils.callbacks import get_eval_callback


def make_env():
    return DummyVecEnv([lambda: gym.make(ENV_NAME)])


def train_ppo():
    learning_rates = [3e-4, 1e-4]
    n_steps_list = [1024, 2048]

    for lr in learning_rates:
        for n_steps in n_steps_list:

            log_path = os.path.join(
                LOG_DIR, "PPO", f"lr_{lr}_nsteps_{n_steps}"
            )
            os.makedirs(log_path, exist_ok=True)

            env = make_env()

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
            )

            eval_callback = get_eval_callback(log_path)

            print(f"\nTraining PPO with lr={lr}, n_steps={n_steps}")

            model.learn(
                total_timesteps=TOTAL_TIMESTEPS,
                callback=eval_callback,
            )

            model.save(os.path.join(log_path, "final_model"))

            env.close()


if __name__ == "__main__":
    train_ppo()