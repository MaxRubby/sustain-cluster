from typing import Dict, Any, List, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from ray.rllib.env.multi_agent_env import MultiAgentEnv


class MultiDCWrapper(MultiAgentEnv):
    """Wrap TaskSchedulingEnv so each DataCenter becomes an independent agent.

    Each agent outputs a *score* (continuous scalar in [0, 1]). The wrapper
    selects the DC with the highest score to schedule **all** current tasks of
    the underlying TaskSchedulingEnv for this step.  If all scores are very
    low (< 0.05), we consider the decision as *defer* (action 0 for base env).

    This is a *minimal* CTDE-compatible wrapper aimed at demonstrating MADDPG
    setup.  You may extend the observation/action design (e.g. bidding per task
    or soft allocation) for higher fidelity.
    """

    def __init__(self, base_env: gym.Env, defer_threshold: float = 0.05):
        super().__init__()
        self.base_env = base_env
        self.defer_threshold = defer_threshold

        # All datacenters defined in cluster manager
        self.dc_objs = list(self.base_env.cluster_manager.datacenters.values())
        self.num_dcs = len(self.dc_objs)
        self.agent_ids: List[str] = [f"dc_{dc.dc_id}" for dc in self.dc_objs]
        # RLlib env checker expects this private attribute
        self._agent_ids = set(self.agent_ids)

        # --- Spaces ---
        # Action: scalar score in [0,1]
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        # Observation space: reuse underlying env's observation space
        # (Assumes Box, adjust if necessary)
        if isinstance(self.base_env.observation_space, spaces.Box):
            self.observation_space = self.base_env.observation_space
        else:
            # Fallback: treat as generic continuous vector
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=self.base_env.observation_space.shape, dtype=np.float32)

    # ---------------------------------------------------------------------
    # MultiAgentEnv API
    # ---------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        obs, info = self.base_env.reset(seed=seed, options=options)
        obs_per_agent = {aid: obs for aid in self.agent_ids}
        info_per_agent = {aid: info for aid in self.agent_ids}
        return obs_per_agent, info_per_agent

    def step(self, action_dict: Dict[str, np.ndarray]):
        """Convert per-agent scores to single action for base env."""
        # Convert actions to floats
        scores = np.array([float(action_dict.get(aid, 0.0)) for aid in self.agent_ids])
        disable_defer = getattr(self.base_env, "disable_defer_action", False)
        if np.max(scores) < self.defer_threshold and not disable_defer:
            env_action = 0  # defer
        else:
            winner_idx = int(np.argmax(scores))
            env_action = winner_idx if disable_defer else winner_idx + 1

        obs, rew, term, trunc, info = self.base_env.step(env_action)

        # Broadcast to agents
        obs_dict = {aid: obs for aid in self.agent_ids}
        rew_dict = {aid: rew for aid in self.agent_ids}
        term_dict = {aid: term for aid in self.agent_ids}
        term_dict["__all__"] = term
        trunc_dict = {aid: trunc for aid in self.agent_ids}
        trunc_dict["__all__"] = trunc
        info_dict = {aid: info for aid in self.agent_ids}
        return obs_dict, rew_dict, term_dict, trunc_dict, info_dict

    # Optional passthroughs
    def render(self, *args, **kwargs):
        return self.base_env.render(*args, **kwargs)
