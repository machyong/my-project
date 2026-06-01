"""This script converts IsaacLab HDF5 datasets into LeRobot Dataset v3 format.

Since LeRobot is evolving rapidly, compatibility with the latest LeRobot versions is not guaranteed.
Please install the following specific versions of the dependencies:

pip install lerobot==0.4.2
pip install numpy==1.26.0

"""

import argparse
import gc
import os

import h5py
import torchvision.transforms.functional as TF
from isaaclab.app import AppLauncher
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tqdm import tqdm

# add argparse arguments
parser = argparse.ArgumentParser(description="Convert IsaacLab dataset to LeRobot Dataset v3.")
parser.add_argument("--task_name", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--task_type",
    type=str,
    default=None,
    help=(
        "Specify task type. If your dataset is recorded with keyboard/gamepad, you should set it to"
        " 'keyboard'/'gamepad', otherwise not to set it and keep default value None."
    ),
)
parser.add_argument(
    "--repo_id",
    type=str,
    default="EverNorif/so101_test_orange_pick",
    help="Repository ID",
)
parser.add_argument(
    "--fps",
    type=int,
    default=30,
    help="Frames per second",
)
parser.add_argument(
    "--hdf5_root",
    type=str,
    default="./datasets",
    help="HDF5 root directory",
)
parser.add_argument(
    "--hdf5_files",
    type=str,
    default=None,
    help="HDF5 files (comma-separated). If not provided, uses dataset.hdf5 in hdf5_root",
)
parser.add_argument(
    "--task_description",
    type=str,
    default=None,
    help="Task description. If not provided, will use the description defined in the task.",
)
parser.add_argument(
    "--push_to_hub",
    action="store_true",
    help="Push to hub",
)
parser.add_argument(
    "--start_episode",
    type=int,
    default=0,
    help="Start episode index (inclusive, 0-based). Default: 0",
)
parser.add_argument(
    "--end_episode",
    type=int,
    default=None,
    help="End episode index (exclusive, 0-based). If not set, process until the last episode.",
)
parser.add_argument(
    "--image_height",
    type=int,
    default=240,
    help="Resize image height (default: 240)",
)
parser.add_argument(
    "--image_width",
    type=int,
    default=320,
    help="Resize image width (default: 320)",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
# default arguments
default_args = {
    "headless": True,
    "enable_cameras": True,
}
app_launcher_args = vars(args_cli)
app_launcher_args.update(default_args)

# launch omniverse app
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app


import gymnasium as gym
import torch
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
from leisaac.utils.env_utils import get_task_type
from leisaac.utils.robot_utils import build_feature_from_env


def add_episode_from_hdf5(
    dataset: LeRobotDataset,
    hdf5_file: str,
    episode_name: str,
    env: ManagerBasedRLEnv | DirectRLEnv,
    dataset_cfg: LeRobotDatasetCfg,
    task: str,
    image_height: int = 240,
    image_width: int = 320,
) -> bool:
    """load_episode() 대신 h5py로 프레임 단위 직접 읽어서 메모리 절약."""

    with h5py.File(hdf5_file, "r") as f:
        ep_path = f"data/{episode_name}"
        if ep_path not in f:
            print(f"Episode path '{ep_path}' not found in HDF5, skip")
            return False

        ep = f[ep_path]

        # 불완전한 에피소드 체크 (actions 없는 경우)
        if "actions" not in ep:
            print(f"Episode {episode_name} has no actions, skip it")
            return False

        # success 체크 (attrs에 있는 경우)
        if "success" in ep.attrs and not bool(ep.attrs["success"]):
            print(f"Episode {episode_name} is not successful, skip it")
            return False

        num_frames = ep["actions"].shape[0]
        if num_frames < 10:
            print(f"Episode {episode_name} has less than 10 frames ({num_frames}), skip it")
            return False

        print(f"Episode {episode_name}: {num_frames} frames")

        # 어떤 obs 키가 있는지 확인
        obs_keys = list(ep["obs"].keys())

        # 이미지 키 목록 (shape이 H,W,C 인 것)
        image_keys = []
        non_image_keys = []
        for k in obs_keys:
            shape = ep[f"obs/{k}"].shape
            if len(shape) == 4 and shape[3] == 3:  # (T, H, W, C)
                image_keys.append(k)
            else:
                non_image_keys.append(k)

        print(f"  Image keys: {image_keys}")
        print(f"  Non-image keys: {non_image_keys}")

        for frame_index in tqdm(range(5, num_frames), desc="Processing each frame"):
            frame_episode = EpisodeData()

            # obs 딕셔너리 구성 (프레임 하나씩만 읽기)
            obs_dict = {}

            for k in non_image_keys:
                obs_dict[k] = [torch.tensor(ep[f"obs/{k}"][frame_index])]

            for k in image_keys:
                img = torch.tensor(ep[f"obs/{k}"][frame_index])  # (H, W, C) uint8
                img = TF.resize(
                    img.permute(2, 0, 1),           # → (C, H, W)
                    [image_height, image_width],
                ).permute(1, 2, 0)                  # → (H, W, C)
                obs_dict[k] = [img]

            frame_episode._data = {
                "obs": obs_dict,
                "actions": [torch.tensor(ep["actions"][frame_index])],
            }

            frame = env.cfg.build_lerobot_frame(frame_episode, dataset_cfg)
            if task is not None:
                frame["task"] = task

            dataset.add_frame(frame=frame)

            del frame_episode
            if frame_index % 200 == 0:
                gc.collect()

    return True


def convert_isaaclab_to_lerobot():
    """automatically build features and dataset"""
    env_cfg = parse_env_cfg(args_cli.task_name, device=args_cli.device, num_envs=1)
    task_type = get_task_type(args_cli.task_name, args_cli.task_type)
    env_cfg.use_teleop_device(task_type)

    env: ManagerBasedRLEnv | DirectRLEnv = gym.make(args_cli.task_name, cfg=env_cfg).unwrapped

    dataset_cfg = LeRobotDatasetCfg(
        repo_id=args_cli.repo_id,
        fps=args_cli.fps,
        robot_type=env_cfg.robot_name,
    )
    dataset_cfg.features = build_feature_from_env(env, dataset_cfg)

    # 이미지 해상도를 리사이즈 크기로 덮어쓰기 (메모리 절약용 리사이즈와 맞춤)
    for feature_key in list(dataset_cfg.features.keys()):
        if feature_key.startswith("observation.images"):
            shape = dataset_cfg.features[feature_key].get("shape", None)
            if shape is not None and len(shape) == 3:
                # shape: (H, W, C) or (C, H, W) 판별
                if shape[2] == 3:  # (H, W, C)
                    dataset_cfg.features[feature_key]["shape"] = (
                        args_cli.image_height,
                        args_cli.image_width,
                        3,
                    )
                elif shape[0] == 3:  # (C, H, W)
                    dataset_cfg.features[feature_key]["shape"] = (
                        3,
                        args_cli.image_height,
                        args_cli.image_width,
                    )
                print(f"Resized feature '{feature_key}' shape: {shape} → {dataset_cfg.features[feature_key]['shape']}")

    dataset = LeRobotDataset.create(
        repo_id=dataset_cfg.repo_id,
        fps=dataset_cfg.fps,
        robot_type=dataset_cfg.robot_type,
        features=dataset_cfg.features,
    )

    if args_cli.hdf5_files is None:
        hdf5_files_list = [os.path.join(args_cli.hdf5_root, "dataset.hdf5")]
    else:
        hdf5_files_list = [
            os.path.join(args_cli.hdf5_root, f.strip()) if not os.path.isabs(f.strip()) else f.strip()
            for f in args_cli.hdf5_files.split(",")
        ]

    now_episode_index = 0
    for hdf5_id, hdf5_file in enumerate(hdf5_files_list):
        print(f"[{hdf5_id+1}/{len(hdf5_files_list)}] Processing hdf5 file: {hdf5_file}")

        # episode 목록을 HDF5DatasetFileHandler 대신 h5py로 직접 읽기
        with h5py.File(hdf5_file, "r") as f:
            all_episode_names = sorted(f["data"].keys())

        start = args_cli.start_episode
        end = args_cli.end_episode  # None이면 마지막까지
        episode_names = all_episode_names[start:end]

        print(f"Found {len(all_episode_names)} episodes total, processing {len(episode_names)}: {episode_names}")

        for episode_name in tqdm(episode_names, desc="Processing each episode"):
            valid = add_episode_from_hdf5(
                dataset=dataset,
                hdf5_file=hdf5_file,
                episode_name=episode_name,
                env=env,
                dataset_cfg=dataset_cfg,
                task=args_cli.task_description,
                image_height=args_cli.image_height,
                image_width=args_cli.image_width,
            )

            gc.collect()
            torch.cuda.empty_cache()

            if valid:
                now_episode_index += 1
                dataset.save_episode()
                print(f"Saving episode {now_episode_index} successfully")
            else:
                dataset.clear_episode_buffer()

    dataset.finalize()

    if args_cli.push_to_hub:
        dataset.push_to_hub()

    print("Finished converting IsaacLab dataset to LeRobot dataset")
    env.close()


if __name__ == "__main__":
    convert_isaaclab_to_lerobot()