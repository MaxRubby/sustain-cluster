import argparse
import os
import yaml

import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

from train_rllib_mappo import ma_env_creator, _build_multiagent_policies


def build_trainer(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_yaml = yaml.safe_load(f)

    algo_cfg = cfg_yaml.get("algorithm", {})

    # ------------------------------------------------------------------
    # Build multi-agent section consistent with training
    # ------------------------------------------------------------------
    env_cfg = algo_cfg.get("env_config", {})
    dc_cfg_path = env_cfg.get("dc_config_path", "configs/env/datacenters.yaml")
    policies, _ = _build_multiagent_policies(dc_cfg_path)

    ma_cfg = algo_cfg.setdefault("multiagent", {})
    ma_cfg["policies"] = policies
    ma_cfg["policy_mapping_fn"] = lambda agent_id, *_, **__: agent_id

    config = PPOConfig().to_dict()
    config.update(algo_cfg)  # Merge yaml params

    return config


def run_evaluation(checkpoint_path: str, config_path: str, num_episodes: int = 10):
    env_name = "GreenDCC_RLlib_MA_Env"
    register_env(env_name, ma_env_creator)

    cfg_dict = build_trainer(config_path)

    # Avoid heavy resources for evaluation
    cfg_dict.update({"num_workers": 0, "explore": False})

    trainer = PPOConfig().update_from_dict(cfg_dict).build()
    trainer.restore(checkpoint_path)

    rewards = []
    for _ in range(num_episodes):
        env = trainer.workers.local_worker().env
        obs, _ = env.reset()
        done = {"__all__": False}
        episode_reward = {aid: 0.0 for aid in obs}
        while not done["__all__"]:
            actions = {
                aid: trainer.compute_single_action(observation=obs_agent, policy_id=aid, explore=False)[0]
                for aid, obs_agent in obs.items()
            }
            obs, rew, done, _, _ = env.step(actions)
            for aid, r in rew.items():
                episode_reward[aid] += r
        rewards.append(sum(episode_reward.values()) / len(episode_reward))

    print(f"Evaluated {num_episodes} episodes. Mean reward per agent: {sum(rewards) / len(rewards):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MAPPO RLlib checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to RLlib checkpoint directory or file")
    parser.add_argument("--config", type=str, default="configs/rllib/mappo_config.yaml", help="YAML config used during training")
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    if ray.is_initialized():
        ray.shutdown()
    ray.init(include_dashboard=False, ignore_reinit_error=True)

    run_evaluation(args.checkpoint, args.config, args.episodes)

    ray.shutdown()
