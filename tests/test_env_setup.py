import os
import sys
import time
import numpy as np
import pytest

# Ensure the project root is on the Python path so that `train_rl_agent` can be imported
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from train_rl_agent import make_env

def test_environment_runs(num_runs = 1000):
    sim_path = "configs/env/sim_config.yaml"
    dc_path = "configs/env/datacenters.yaml"
    reward_path = "configs/env/reward_config.yaml"
    times = []  # Define the times list
    for _ in range(num_runs):
        env = make_env(sim_path, dc_path, reward_path, writer=None)
        start = time.perf_counter()
        obs, _ = env.reset(seed=123)
        times.append(time.perf_counter() - start)
        assert isinstance(obs, list)
        if len(obs) > 0:
            assert isinstance(obs[0], list) or isinstance(obs[0], float) or isinstance(obs[0], np.ndarray)
    print(sum(times) / len(times))

if __name__ == "__main__":
    test_environment_runs()