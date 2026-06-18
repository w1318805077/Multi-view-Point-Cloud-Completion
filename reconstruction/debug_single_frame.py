#!/usr/bin/env python3
"""单帧点云 — 读取第0帧 RGBD，变换到世界坐标系保存为 debug_frame0_{obj_name}.ply。

用法:
  python debug_single_frame.py --input captured/ball_clean --obj-name ball
"""

import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R

HAND_EYE_JSON = Path("calib_result/hand_eye_result.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="分割后的数据目录")
    parser.add_argument("--obj-name", required=True, help="物体类别名 (用于输出文件名)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    obj_name = args.obj_name

    # ---- 1. 读取数据 ----
    color_path = input_dir / "color_000.png"
    depth_path = input_dir / "depth_000.png"

    color_bgr = cv2.imread(str(color_path))
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if color_bgr is None or depth_raw is None:
        print(f"错误: 找不到 {color_path} / {depth_path}")
        sys.exit(1)

    depth_m = depth_raw.astype(np.float32) / 1000.0
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

    with open(input_dir / "intrinsics.json") as f:
        intr = json.load(f)

    intrinsics = o3d.camera.PinholeCameraIntrinsic(
        intr["width"], intr["height"],
        intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    )

    # ---- 2. 构建相机点云 ----
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(color_rgb)),
        o3d.geometry.Image(np.ascontiguousarray(depth_m.astype(np.float32))),
        depth_scale=1.0, depth_trunc=3.0,
        convert_rgb_to_intensity=False,
    )
    pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)

    # ---- 3. T_world_cam (已验证: xyz + inv) ----
    robot_poses = np.load(input_dir / "robot_poses.npy")
    pose0 = robot_poses[0]

    with open(HAND_EYE_JSON) as f:
        he = json.load(f)
    T_cam2gripper = np.linalg.inv(np.array(he["T_gripper_cam"]["matrix"]))

    t_m = np.array(pose0[:3]) / 1000.0
    rot = R.from_euler("xyz", pose0[3:], degrees=True)
    T_b2e = np.eye(4)
    T_b2e[:3, :3] = rot.as_matrix()
    T_b2e[:3, 3] = t_m
    T_wc = T_b2e @ T_cam2gripper

    pcd_world = o3d.geometry.PointCloud(pcd_cam)
    pcd_world.transform(T_wc)

    out_path = f"output/single_frame/debug_frame0_{obj_name}.ply"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(out_path, pcd_world)
    pts_w = np.asarray(pcd_world.points)
    print(f"单帧世界点云: {len(pts_w)} 点 → {out_path}")
    print(f"  X: {pts_w[:,0].min():.3f}~{pts_w[:,0].max():.3f}")
    print(f"  Y: {pts_w[:,1].min():.3f}~{pts_w[:,1].max():.3f}")
    print(f"  Z: {pts_w[:,2].min():.3f}~{pts_w[:,2].max():.3f}")


if __name__ == "__main__":
    main()
