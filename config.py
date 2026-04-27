ENV_NAME = "CartPole-v1"

# Seeds for reproducibility (final runs)
SEEDS = [42, 123, 2024]

# Logging directory
LOG_DIR = "./logs/"

# Training settings
TOTAL_TIMESTEPS = 100_000

# Evaluation settings
EVAL_FREQ = 5000
EVAL_EPISODES = 10

# Plot smoothing
SMOOTH_WINDOW = 50