import os
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym
from config import ENV_NAME, EVAL_FREQ, EVAL_EPISODES


def make_eval_env():
    return DummyVecEnv([lambda: gym.make(ENV_NAME)])


def get_eval_callback(log_path):
    eval_env = make_eval_env()

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=log_path,
        log_path=log_path,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
        render=False,
    )

    return eval_callback