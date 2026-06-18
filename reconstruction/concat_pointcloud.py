#!/usr/bin/env python3
"""多帧点云拼接 —— 每帧 back-project → world → 拼在一起 → 降采样去重。

用法:
  python concat_pointcloud.py -i captured/my_object_clean --hand-eye calib_result/hand_eye_result.json
"""

import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("--hand-eye", required=True)
    parser.add_argument("--voxel", type=float, default=0.002, help="降采样体素 (m)")
    parser.add_argument("--nb-neighbors", type=int, default=20, help="去离群点邻居数")
    parser.add_argument("--std-ratio", type=float, default=1.5, help="去离群点标准差倍数")
    args = parser.parse_args()

    data_dir = Path(args.input)
    color_files = sorted(data_dir.glob("color_*.png"))
    depth_files = sorted(data_dir.glob("depth_*.png"))
    robot_poses = np.load(data_dir / "robot_poses.npy")

    with open(data_dir / "intrinsics.json") as f:
        intr = json.load(f)
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    intrinsics = o3d.camera.PinholeCameraIntrinsic(
        intr["width"], intr["height"], fx, fy, cx, cy
    )

    with open(args.hand_eye) as f:
        he = json.load(f)
    T_gripper_cam = np.array(he["T_gripper_cam"]["matrix"])
    T_cam2gripper = np.linalg.inv(T_gripper_cam)

    print(f"帧数: {len(color_files)}")
    all_pcds = []

    for idx in range(len(color_files)):
        color = cv2.imread(str(color_files[idx]))
        depth_raw = cv2.imread(str(depth_files[idx]), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth_m = depth_raw.astype(np.float32) / 1000.0
        nz = (depth_m > 0).sum()
        if nz < 100:
            continue

        color_rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(color_rgb)),
            o3d.geometry.Image(np.ascontiguousarray(depth_m)),
            depth_scale=1.0, depth_trunc=3.0, convert_rgb_to_intensity=False
        )
        pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)

        # 位姿: 与 debug_single_frame.py 完全一致
        pose = robot_poses[idx]
        t_m = np.array(pose[:3]) / 1000.0
        rot = R.from_euler("xyz", pose[3:], degrees=True)
        T_b2e = np.eye(4)
        T_b2e[:3, :3] = rot.as_matrix()
        T_b2e[:3, 3] = t_m
        T_wc = T_b2e @ T_cam2gripper
        pcd_cam.transform(T_wc)
        all_pcds.append(pcd_cam)

        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"  {idx+1}/{len(color_files)} ", end="", flush=True)
    print()

    if not all_pcds:
        print("无有效帧!"); return

    merged = all_pcds[0]
    for p in all_pcds[1:]:
        merged += p

    print(f"合并后: {len(merged.points)} 点")

    # 降采样
    merged = merged.voxel_down_sample(args.voxel)
    print(f"降采样 (voxel={args.voxel*1000:.0f}mm): {len(merged.points)} 点")

    # 去离群点
    cl, ind = merged.remove_statistical_outlier(args.nb_neighbors, args.std_ratio)
    print(f"去离群点: {len(cl.points)} 点")

    out_path = data_dir / "concat_pointcloud.ply"
    o3d.io.write_point_cloud(str(out_path), cl)
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
