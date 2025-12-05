from typing import Dict, Any, Tuple, List
import gymnasium as gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv


class ReplicatedMAWrapper(MultiAgentEnv):
    """Wrap a single-agent env so RLlib sees *num_agents* independent agents.

    Each agent receives the *same* observation and reward. Only the *first*
    agent's action (``agent_0``) is forwarded to the underlying env. This is a
    minimal demonstration wrapper useful for experimenting with multi-agent
    algorithms (e.g. MADDPG) when the base environment itself is not
    intrinsically multi-agent.

    Parameters
    ----------
    base_env : gym.Env
        The underlying single-agent environment.
    num_agents : int, default 3
        How many logical agents to expose.
    """

    def __init__(self, base_env: gym.Env, num_agents: int = 3):
        super().__init__()
        self.base_env = base_env
        self.num_agents = num_agents

        self.agent_ids: List[str] = [f"agent_{i}" for i in range(num_agents)]

        # MultiAgentEnv requires "action_space_dict" etc. but providing a single
        # space is sufficient – RLlib will broadcast it.
        self.action_space = base_env.action_space
        self.observation_space = base_env.observation_space

    # ------------------------------------------------------------------
    # MultiAgentEnv API
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.base_env.reset(seed=seed, options=options)
        obs_dict = {agent_id: obs for agent_id in self.agent_ids}
        info_dict = {agent_id: info for agent_id in self.agent_ids}
        return obs_dict, info_dict

    def step(self, action_dict: Dict[str, Any]):
        # Use the action of agent_0; others are ignored.
        main_action = action_dict.get("agent_0")
        obs, reward, terminated, truncated, info = self.base_env.step(main_action)

        obs_dict = {agent_id: obs for agent_id in self.agent_ids}
        reward_dict = {agent_id: reward for agent_id in self.agent_ids}
        terminated_dict = {agent_id: terminated for agent_id in self.agent_ids}
        terminated_dict["__all__"] = terminated
        truncated_dict = {agent_id: truncated for agent_id in self.agent_ids}
        truncated_dict["__all__"] = truncated
        info_dict = {agent_id: info for agent_id in self.agent_ids}
        return obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict

    # ------------------------------------------------------------------
    # Convenience pass-throughs
    # ------------------------------------------------------------------

    def render(self, *args, **kwargs):
        return self.base_env.render(*args, **kwargs)
