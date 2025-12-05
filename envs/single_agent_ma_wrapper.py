from typing import Dict, Tuple, Any

import gymnasium as gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv


class SingleAgentMAWrapper(MultiAgentEnv):
    """Wrap a standard single-agent Gymnasium environment so it can be used
    with RLlib's multi-agent algorithms (e.g. MADDPG).

    RLlib's multi-agent interface requires that *all* return values of
    ``reset`` and ``step`` are dictionaries keyed by agent_id and that the
    dictionaries additionally contain the special "__all__" key for the
    *terminated* and *truncated* dicts.

    The wrapper exposes exactly one agent with id ``"agent_0"`` whose action
    and observation spaces are identical to the wrapped single-agent env.
    """

    SINGLE_AGENT_ID = "agent_0"

    def __init__(self, base_env: gym.Env):
        self.base_env = base_env
        # In RLlib 2.x ``MultiAgentEnv`` requires these attributes.
        self.action_space = base_env.action_space
        self.observation_space = base_env.observation_space

    # ---------------------------------------------------------------------
    # Required MultiAgentEnv API
    # ---------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.base_env.reset(seed=seed, options=options)
        obs_dict = {self.SINGLE_AGENT_ID: obs}
        info_dict = {self.SINGLE_AGENT_ID: info}
        return obs_dict, info_dict

    def step(self, action_dict: Dict[str, Any]):
        # Extract the single action; ignore keys other than our single agent
        action = action_dict.get(self.SINGLE_AGENT_ID)
        obs, reward, terminated, truncated, info = self.base_env.step(action)

        obs_dict = {self.SINGLE_AGENT_ID: obs}
        reward_dict = {self.SINGLE_AGENT_ID: reward}
        terminated_dict = {self.SINGLE_AGENT_ID: terminated, "__all__": terminated}
        truncated_dict = {self.SINGLE_AGENT_ID: truncated, "__all__": truncated}
        info_dict = {self.SINGLE_AGENT_ID: info}
        return obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict

    # ------------------------------------------------------------------
    # Convenience helpers (optional)
    # ------------------------------------------------------------------

    def render(self, *args, **kwargs):
        return self.base_env.render(*args, **kwargs)
