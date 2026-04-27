import os

steps = [
    "envs/random_baseline.py",
    "training/train_dqn.py",
    "training/train_ppo.py",
    "training/train_final.py",
    "analysis/plot_results.py"
]

for step in steps:
    print(f"\n Running {step}...\n")
    result = os.system(f"python {step}")

    if result != 0:
        print(f"\n Error occurred in {step}, stopping execution.")
        break

print("\n Pipeline execution finished.")