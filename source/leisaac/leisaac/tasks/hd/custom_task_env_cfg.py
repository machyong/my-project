import torch

from isaaclab.assets import AssetBaseCfg, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from leisaac.assets.scenes.custom_scene import CUSTOM_SCENE_CFG, CUSTOM_SCENE_USD_PATH
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from leisaac.utils.domain_randomization import domain_randomization, randomize_object_uniform

from ..template import (
    SingleArmObservationsCfg,
    SingleArmTaskEnvCfg,
    SingleArmTaskSceneCfg,
    SingleArmTerminationsCfg,
)


@configclass
class CustomTaskSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the custom task."""

    scene: AssetBaseCfg = CUSTOM_SCENE_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")


def objects_in_holes(
    env,
    red_cfg: SceneEntityCfg,
    green_cfg: SceneEntityCfg,
    blue_cfg: SceneEntityCfg,
    red_hole_x: float,
    red_hole_y: float,
    green_hole_x: float,
    green_hole_y: float,
    blue_hole_x: float,
    blue_hole_y: float,
    xy_threshold: float,
):
    """Termination condition: any one of the three objects placed into its hole."""

    def in_hole(obj_cfg, hole_x, hole_y, z_threshold):
        obj: RigidObject = env.scene[obj_cfg.name]
        obj_x = obj.data.root_pos_w[:, 0]
        obj_y = obj.data.root_pos_w[:, 1]
        obj_z = obj.data.root_pos_w[:, 2]
        in_x = (obj_x - hole_x).abs() < xy_threshold
        in_y = (obj_y - hole_y).abs() < xy_threshold
        in_z = obj_z < z_threshold
        return in_x & in_y & in_z

    red_done   = in_hole(red_cfg,   red_hole_x,   red_hole_y, 0.04)
    green_done = in_hole(green_cfg, green_hole_x, green_hole_y, 0.04)
    blue_done      = in_hole(blue_cfg,      blue_hole_x,      blue_hole_y, 0.04)

    return red_done & green_done & blue_done

# def objects_in_holes(
#     env,
#     square_cfg: SceneEntityCfg,
#     square_hole_x: float,
#     square_hole_y: float,
#     xy_threshold: float,
# ):
#     """Termination condition: Only the square object (Cube) placed into its hole."""
    
#     obj: RigidObject = env.scene[square_cfg.name]
    
#     # 현재 Cube의 월드 좌표에서 환경의 원점을 빼서 상대 좌표 계산
#     obj_x = obj.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
#     obj_y = obj.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    
#     # 목표 위치와의 거리 차이가 임계값(threshold) 이내인지 확인
#     in_x = (obj_x - square_hole_x).abs() < xy_threshold
#     in_y = (obj_y - square_hole_y).abs() < xy_threshold
    
#     return in_x & in_y


@configclass
@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    success = DoneTerm(
        func=objects_in_holes,
        params={
            "red_cfg":      SceneEntityCfg("Cube_red"),
            "green_cfg":    SceneEntityCfg("Cube_green"),
            "blue_cfg":         SceneEntityCfg("Cube_blue"),
            "red_hole_x":    0.12069658190011978,
            "red_hole_y":   -0.27320945262908936,
            "green_hole_x":  0.25804129242897034,
            "green_hole_y": -0.2776433527469635,
            "blue_hole_x":       0.4020163416862488,
            "blue_hole_y":      -0.2714490294456482,
            "xy_threshold": 0.02,
        },
    )

# @configclass
# class TerminationsCfg(SingleArmTerminationsCfg):
#     """Termination configuration for the custom task."""

#     success = DoneTerm(
#         func=objects_in_holes,
#         params={
#             # Cube(사각기둥) 에셋 설정
#             "square_cfg":   SceneEntityCfg("Cube"),
            
#             # Cube가 들어가야 할 구멍 위치
#             "square_hole_x":   -0.4068,
#             "square_hole_y":    0.4738,
            
#             # 허용 오차 (2cm)
#             "xy_threshold": 0.02,
#         },
#     )


@configclass
class CustomTaskEnvCfg(SingleArmTaskEnvCfg):
    """Configuration for the custom task environment."""

    scene: CustomTaskSceneCfg = CustomTaskSceneCfg(env_spacing=8.0)

    observations: SingleArmObservationsCfg = SingleArmObservationsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    task_description: str = (
        "Insert the cubes in the hole"
    )

    def __post_init__(self) -> None:
        super().__post_init__()

        # ----- 탑 카메라 뷰포트 -----
        # Translate: (0.25, -0.04485, 0.30171)
        # self.viewer.eye    = (0.25, -0.04485, 1.60)
        # self.viewer.eye    = (0.7114580773127321, 0.25246663449203094, 0.4112181665727743)
        # self.viewer.lookat = (-56.266, 27.136, 162.302)
        self.viewer.eye    = (0.5, -1., 1.5)   # 뒤쪽 3m, 높이 1.5m
        self.viewer.lookat = (0.0, 0.0, -0.8)

        # ----- 로봇 초기 위치 -----
        # Translate: (0.277, -0.475, 0.07), Orient Z: 180도
        self.scene.robot.init_state.pos = (0.277, -0.475, 0.07)

        # ----- USD에서 서브 에셋 파싱 -----
        parse_usd_and_create_subassets(CUSTOM_SCENE_USD_PATH, self)

        # ----- 도메인 랜덤화 (최소 단위: ±0.001m) -----
        domain_randomization(
            self,
            random_options=[
                randomize_object_uniform(
                    "Cube_red",  # 원기둥
                    pose_range={
                        "x": (-0.0, 0.0),
                        "y": (-0.0, 0.0),
                        "z": (0.0, 0.0),
                    },
                ),
                randomize_object_uniform(
                    "Cube_green",  # 6각기둥
                    pose_range={
                        "x": (-0.0, 0.0),
                        "y": (-0.0, 0.0),
                        "z": (0.0, 0.0),
                    },
                ),
                randomize_object_uniform(
                    "Cube_blue",  # 4각기둥
                    pose_range={
                        "x": (-0.0, 0.0),
                        "y": (-0.0, 0.0),
                        "z": (0.0, 0.0),
                    },
                ),
            ],
        )
        
 