import gymnasium as gym

gym.register(
    id="LeIsaac-HD-v0",  # ← HD-v0 대신 LeIsaac-HD-v0
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.custom_task_env_cfg:CustomTaskEnvCfg",
    },
)