from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from leisaac.utils.constant import ASSETS_ROOT

"""Configuration for the Custom Scene"""
SCENES_ROOT = Path(ASSETS_ROOT) / "scenes"

CUSTOM_SCENE_USD_PATH = str(SCENES_ROOT / "hd" / "hd_stage.usd")



CUSTOM_SCENE_CFG = AssetBaseCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=CUSTOM_SCENE_USD_PATH,
    )
)
# 실제로 어떤 cfg가 쓰이는지 확인
print(CUSTOM_SCENE_CFG.spawn.usd_path)  # 로그로 확인
print(f"[DEBUG] USD Path: {CUSTOM_SCENE_USD_PATH}")
print(f"[DEBUG] CFG USD Path: {CUSTOM_SCENE_CFG.spawn.usd_path}")