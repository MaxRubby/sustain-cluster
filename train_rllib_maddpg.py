# train_rllib_maddpg.py
"""Train TaskSchedulingEnv with RLlib's MADDPG algorithm.

This script reuses the existing ``env_creator`` from ``train_rllib_ppo.py``
and wraps the resulting single-agent environment with a light-weight
``SingleAgentMAWrapper`` so that it satisfies RLlib's multi-agent API
requirements. The wrapper exposes exactly one agent (``"agent_0"``).
"""

import os
import yaml
import argparse
import datetime
import logging

import ray
from ray import air, tune
from ray.tune.registry import register_env
from ray.tune import CLIReporter

# -----------------------------------------------------------------------------
# Local imports
# -----------------------------------------------------------------------------
try:
    from train_rllib_ppo import env_creator as _base_env_creator
except ImportError as exc:
    raise ImportError("Could not import env_creator from train_rllib_ppo.py. "
                      "Ensure that script is in PYTHONPATH.") from exc

import yaml as _yaml
from envs.multi_dc_wrapper import MultiDCWrapper


# -----------------------------------------------------------------------------
# Environment creator for RLlib (returns a MultiAgentEnv instance)
# -----------------------------------------------------------------------------

def ma_env_creator(env_config):
    """Return a multi-agent wrapper exposing *num_agents* agents (default 3)."""
    base_env = _base_env_creator(env_config)
    return MultiDCWrapper(base_env)


# -----------------------------------------------------------------------------
# Main training entry-point
# -----------------------------------------------------------------------------

def main(args: argparse.Namespace):
    env_name = "GreenDCC_RLlib_MA_Env"
    register_env(env_name, ma_env_creator)

    # ------------------------------------------------------------------
    # Load RLlib config (YAML) and inject environment name
    # ------------------------------------------------------------------
    with open(args.rllib_config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    algo_cfg = full_cfg.get("algorithm", {})
    run_cfg = full_cfg.get("run_config", {})

    algo_cfg["env"] = env_name

    # ------------------------------------------------------------------
    # Ensure proper multi-agent section (single shared policy)
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Build multi-agent policies per DC (independent policies)
    # ------------------------------------------------------------------
    # Infer number of DCs by reading dc_config file
    dc_cfg_path = algo_cfg.get("env_config", {}).get("dc_config_path", "configs/env/datacenters.yaml")
    try:
        with open(dc_cfg_path, "r", encoding="utf-8") as _f:
            dc_cfg_data = _yaml.safe_load(_f)
            dc_list = dc_cfg_data.get("datacenters", dc_cfg_data)  # handle list or dict
            num_agents = len(dc_list)
    except Exception:
        num_agents = 1
    agent_ids = [f"dc_{i+1}" for i in range(num_agents)]

    ma_cfg = algo_cfg.setdefault("multiagent", {})
    try:
        from ray.rllib.policy.policy_spec import PolicySpec  # Ray >=2.5
        ma_cfg["policies"] = {aid: PolicySpec() for aid in agent_ids}
    except ImportError:
        # Ray <2.5: fallback to 4-tuple (None -> auto infer spaces)
        ma_cfg["policies"] = {aid: (None, None, None, {}) for aid in agent_ids}

    # Provide a deterministic mapping fn: identity mapping
    if ma_cfg.get("policy_mapping_fn") is None:
        ma_cfg["policy_mapping_fn"] = lambda agent_id, *_, **__: agent_id

    # ------------------------------------------------------------------
    # Initialize Ray
    # ------------------------------------------------------------------
    if ray.is_initialized():
        ray.shutdown()

    ray.init(
        num_cpus=args.num_cpus or os.cpu_count(),
        num_gpus=args.num_gpus or 0,
        include_dashboard=False,
        ignore_reinit_error=True,
        logging_level=logging.ERROR if not args.ray_verbose else logging.INFO,
    )

    # ------------------------------------------------------------------
    # Set up Tune experiment
    # ------------------------------------------------------------------
    reporter = CLIReporter(max_progress_rows=10)

    experiment_name = run_cfg.get(
        "name",
        f"GreenDCC_MADDPG_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    stop_conditions = run_cfg.get("stop", {"training_iteration": 100})

    tuner = tune.Tuner(
        "MADDPG",
        param_space=algo_cfg,
        run_config=air.RunConfig(
            name=experiment_name,
            stop=stop_conditions,
            checkpoint_config=air.CheckpointConfig(**run_cfg.get("checkpoint_config", {})),
            verbose=run_cfg.get("verbose", 1),
            storage_path=os.path.expanduser(args.results_dir),
            progress_reporter=reporter,
        ),
    )

    print(f"Starting MADDPG Tune experiment: {experiment_name}")
    results = tuner.fit()
    print("Training finished.")

    print("\n--- Summary of Trial Statuses ---")
    print(f"Total trials: {len(results)}")
    print(f"Number of terminated (successful) trials: {results.num_terminated}")
    print(f"Number of errored trials: {results.num_errors}")

    ray.shutdown()
    print("Ray shutdown.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GreenDCC using RLlib MADDPG")
    parser.add_argument(
        "--rllib-config",
        type=str,
        default="configs/rllib/maddpg_config.yaml",
        help="Path to the RLlib MADDPG YAML config.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="~/ray_results",
        help="Directory to store Tune results.",
    )
    parser.add_argument("--num-cpus", type=int, default=None)
    parser.add_argument("--num-gpus", type=int, default=0)
    parser.add_argument("--ray-verbose", action="store_true")

    cli_args = parser.parse_args()
    main(cli_args)
