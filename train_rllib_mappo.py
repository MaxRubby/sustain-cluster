import os
import argparse
import datetime
import logging
import yaml

import ray
from ray import air, tune
from ray.tune.registry import register_env
from ray.tune import CLIReporter

# -----------------------------------------------------------------------------
# Re-use single-agent env_creator and wrap with MultiDCWrapper for multi-agent
# -----------------------------------------------------------------------------
try:
    from train_rllib_ppo import env_creator as _base_env_creator
except ImportError as exc:
    raise ImportError("Could not import env_creator from train_rllib_ppo.py. Ensure it is on PYTHONPATH.") from exc

from envs.multi_dc_wrapper import MultiDCWrapper

import yaml as _yaml  # For quick YAML loading inside helper

# -----------------------------------------------------------------------------
# Environment creator returning an RLlib MultiAgentEnv
# -----------------------------------------------------------------------------

def ma_env_creator(env_config):
    """Create MultiDCWrapper-wrapped env for MAPPO training.

    The underlying *single-agent* TaskSchedulingEnv is created via the shared
    ``env_creator`` used by PPO/APPO scripts.  One data-centre == one RL agent.
    """
    base_env = _base_env_creator(env_config)
    return MultiDCWrapper(base_env)


# -----------------------------------------------------------------------------
# Helper: build independent policies (one per datacentre)
# -----------------------------------------------------------------------------

def _build_multiagent_policies(dc_config_path: str):
    """Read datacentre config YAML and return dict of RLlib PolicySpec objects."""
    try:
        with open(dc_config_path, "r", encoding="utf-8") as _f:
            dc_cfg = _yaml.safe_load(_f)
            # Config file could be list or dict wrapped under top-level key
            if isinstance(dc_cfg, dict) and "datacenters" in dc_cfg:
                dc_list = dc_cfg["datacenters"]
            else:
                dc_list = dc_cfg
            num_agents = len(dc_list)
    except Exception:
        # Fallback: assume one agent to avoid crash, though training will be wrong
        num_agents = 1

    agent_ids = [f"dc_{i+1}" for i in range(num_agents)]

    # Compose policies dict using PolicySpec if available (RLlib ≥2.5)
    try:
        from ray.rllib.policy.policy_spec import PolicySpec  # type: ignore
        policies = {aid: PolicySpec() for aid in agent_ids}
    except ImportError:
        # Older RLlib – use 4-tuple form (None -> auto-infer spaces)
        policies = {aid: (None, None, None, {}) for aid in agent_ids}

    return policies, agent_ids


# -----------------------------------------------------------------------------
# Main entry-point
# -----------------------------------------------------------------------------

def main(args: argparse.Namespace):
    env_name = "GreenDCC_RLlib_MA_Env"
    register_env(env_name, ma_env_creator)

    # -----------------------------
    # Load base YAML config
    # -----------------------------
    with open(args.rllib_config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    algo_cfg = full_cfg.get("algorithm", {})
    run_cfg = full_cfg.get("run_config", {})

    # Inject env name
    algo_cfg["env"] = env_name

    # ------------------------------------------------------------------
    # Build multi-agent section with independent policies per datacentre
    # ------------------------------------------------------------------
    env_cfg_in_algo = algo_cfg.get("env_config", {})
    dc_cfg_path = env_cfg_in_algo.get("dc_config_path", "configs/env/datacenters.yaml")
    policies, agent_ids = _build_multiagent_policies(dc_cfg_path)

    ma_cfg = algo_cfg.setdefault("multiagent", {})
    ma_cfg["policies"] = policies

    # Identity mapping: policy id == agent id
    ma_cfg["policy_mapping_fn"] = lambda agent_id, *_, **__: agent_id

    # -----------------------------
    # Ray init
    # -----------------------------
    if ray.is_initialized():
        ray.shutdown()

    ray.init(
        num_cpus=args.num_cpus or os.cpu_count(),
        num_gpus=args.num_gpus or 0,
        include_dashboard=False,
        ignore_reinit_error=True,
        logging_level=logging.ERROR if not args.ray_verbose else logging.INFO,
    )

    # Reporter for Tune cli progress
    reporter = CLIReporter(max_progress_rows=10)
    reporter.add_metric_column("evaluation/episode_reward_mean")

    experiment_name = run_cfg.get(
        "name", f"GreenDCC_MAPPO_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    stop_conditions = run_cfg.get("stop", {"training_iteration": 100})

    tuner = tune.Tuner(
        "PPO",  # RLlib algorithm used for MAPPO (independent PPO per agent)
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

    print(f"Starting MAPPO (multi-agent PPO) Tune experiment: {experiment_name} with {len(agent_ids)} agents")
    results = tuner.fit()
    print("Training finished.")

    print("\n--- Summary of Trial Statuses ---")
    print(f"Total trials: {len(results)}")
    print(f"Number of terminated (successful) trials: {results.num_terminated}")
    print(f"Number of errored trials: {results.num_errors}")

    ray.shutdown()
    print("Ray shutdown.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GreenDCC using multi-agent PPO (MAPPO)")
    parser.add_argument(
        "--rllib-config",
        type=str,
        default="configs/rllib/mappo_config.yaml",
        help="Path to the RLlib MAPPO YAML config.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="~/ray_results",
        help="Directory to store Tune results.",
    )
    parser.add_argument("--num-cpus", type=int, default=8)
    parser.add_argument("--num-gpus", type=int, default=0)
    parser.add_argument("--ray-verbose", action="store_true")

    cli_args = parser.parse_args()
    main(cli_args)
