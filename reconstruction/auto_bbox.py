#!/usr/bin/env python3
"""
自动检测 TSDF 包围盒 (--bbox 参数)。

原理:
  1. 从所有帧的深度图采样世界坐标点
  2. 体素降采样 → DBSCAN 聚类 → 取最大簇 (排除离群飞点)
  3. 从最大簇的 2%~98% 分位数计算 bbox

用法:
  python auto_bbox.py -i captured/my_object --hand-eye calib_result/hand_eye_result.json
  python auto_bbox.py -i captured/my_object_clean --hand-eye calib_result/hand_eye_result.json --max-depth 0.6
"""

import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.cluster import DBSCAN


def load_data(data_dir, hand_eye_path, rotation_order="xyz"):
    data_dir = Path(data_dir)
    color_files = sorted(data_dir.glob("color_*.png"))
    depth_files = sorted(data_dir.glob("depth_*.png"))
    robot_poses = np.load(data_dir / "robot_poses.npy")

    with open(data_dir / "intrinsics.json") as f:
        intr = json.load(f)
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]

    with open(hand_eye_path) as f:
        he = json.load(f)
    T_gripper_cam = np.array(he["T_gripper_cam"]["matrix"])
    T_cam2gripper = np.linalg.inv(T_gripper_cam)

    poses = []
    for pose in robot_poses:
        t_m = np.array(pose[:3]) / 1000.0
        rot = R.from_euler(rotation_order, pose[3:], degrees=True)
        T_b2e = np.eye(4)
        T_b2e[:3, :3] = rot.as_matrix()
        T_b2e[:3, 3] = t_m
        poses.append(T_b2e @ T_cam2gripper)

    return list(zip(color_files, depth_files)), poses, (fx, fy, cx, cy)


def voxel_downsample(pts, voxel_size=0.01):
    """体素降采样，减少噪声主导的离群点权重"""
    if len(pts) == 0:
        return pts
    grid = np.floor(pts / voxel_size).astype(np.int64)
    _, idx = np.unique(grid, axis=0, return_index=True)
    return pts[idx]


def main():
    parser = argparse.ArgumentParser(description="自动检测 TSDF 包围盒")
    parser.add_argument("-i", "--input", required=True, help="RGBD 帧目录")
    parser.add_argument("--hand-eye", required=True, help="手眼标定 JSON")
    parser.add_argument("--max-depth", type=float, default=3.0, help="最大深度 (m, 默认 3.0)")
    parser.add_argument("--min-depth", type=float, default=0.1, help="最小深度 (m, 默认 0.1)")
    parser.add_argument("--eps", type=float, default=0.03,
                        help="DBSCAN 邻域半径 (m, 默认 0.03)")
    parser.add_argument("--min-samples", type=int, default=20,
                        help="DBSCAN 最小样本数 (默认 20)")
    parser.add_argument("--margin", type=float, default=0.03,
                        help="包围盒边距 (m, 默认 0.03)")
    parser.add_argument("--voxel", type=float, default=0.01,
                        help="下采样体素 (m, 默认 0.01)")
    parser.add_argument("--sample", type=int, default=4,
                        help="深度图采样步长 (默认 4)")
    args = parser.parse_args()

    print("=" * 60)
    print("  TSDF 包围盒自动检测 (DBSCAN 聚类)")
    print("=" * 60)

    rgbd_list, poses, (fx, fy, cx, cy) = load_data(
        args.input, args.hand_eye
    )
    print(f"数据: {len(rgbd_list)} 帧")
    print(f"  深度范围: {args.min_depth}~{args.max_depth} m")

    # ---- 1. 从所有帧采样世界坐标点 ----
    all_pts = []
    for idx in range(len(rgbd_list)):
        color_path, depth_path = rgbd_list[idx]
        pose = poses[idx]
        sys.stdout.write(f"\r  采样 {idx+1}/{len(rgbd_list)} ..."); sys.stdout.flush()

        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth_m = depth_raw.astype(np.float32) / 1000.0
        h, w = depth_m.shape

        s = args.sample
        d_sampled = depth_m[::s, ::s]
        valid = (d_sampled > args.min_depth) & (d_sampled < args.max_depth)
        if valid.sum() < 50:
            continue

        # 像素坐标
        u_grid, v_grid = np.meshgrid(
            np.arange(0, w, s, dtype=np.float64),
            np.arange(0, h, s, dtype=np.float64),
            indexing='xy'
        )
        u, v = u_grid[valid], v_grid[valid]
        z = d_sampled[valid]
        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy
        pts_cam = np.column_stack([x_cam, y_cam, z])

        R_wc, t_wc = pose[:3, :3], pose[:3, 3]
        pts_world = (R_wc @ pts_cam.T).T + t_wc
        all_pts.append(pts_world)

    print()
    all_pts = np.concatenate(all_pts, axis=0)
    print(f"  原始采样点: {len(all_pts)}")

    # ---- 2. 体素降采样 ----
    pts_down = voxel_downsample(all_pts, voxel_size=args.voxel)
    print(f"  降采样后: {len(pts_down)} 点 (体素={args.voxel*1000:.0f}mm)")

    # ---- 3. DBSCAN 聚类 ----
    print(f"  DBSCAN: eps={args.eps*1000:.0f}mm, min_samples={args.min_samples} ...")
    clustering = DBSCAN(eps=args.eps, min_samples=args.min_samples, n_jobs=-1).fit(pts_down)
    labels = clustering.labels_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    print(f"  聚类数: {n_clusters}, 噪声点: {n_noise} ({n_noise/len(labels)*100:.1f}%)")

    # ---- 4. 取最大簇 ----
    # 排除噪声 (-1)，找最大簇
    valid_labels = labels[labels >= 0]
    if len(valid_labels) == 0:
        print("[错误] DBSCAN 未找到任何簇，尝试减小 --eps 或增大 --min-samples")
        sys.exit(1)

    main_label = np.bincount(valid_labels).argmax()
    main_mask = labels == main_label
    main_pts = pts_down[main_mask]

    # 在每个轴上去 1%~99% 分位数 (进一步去尾巴)
    lo = np.percentile(main_pts, 1, axis=0)
    hi = np.percentile(main_pts, 99, axis=0)

    bbox_min = lo - args.margin
    bbox_max = hi + args.margin

    span = bbox_max - bbox_min
    for a in range(3):
        if span[a] < 0.02:
            mid = (bbox_min[a] + bbox_max[a]) / 2
            bbox_min[a] = mid - 0.03
            bbox_max[a] = mid + 0.03

    # ---- 5. 输出 ----
    print(f"\n  最大簇: {main_mask.sum()} 点 "
          f"({main_mask.sum()/len(pts_down)*100:.1f}%)")
    for i, name in enumerate(["X", "Y", "Z"]):
        print(f"    簇 {name}: {main_pts[:,i].min():.3f}~{main_pts[:,i].max():.3f}")

    print(f"\n{'═' * 60}")
    print(f"  推荐的 --bbox 参数:")
    print(f"  --bbox {bbox_min[0]:.3f} {bbox_min[1]:.3f} {bbox_min[2]:.3f} "
          f"{bbox_max[0]:.3f} {bbox_max[1]:.3f} {bbox_max[2]:.3f}")
    print(f"{'═' * 60}")

    print(f"\n  各轴范围:")
    for i, name in enumerate(["X", "Y", "Z"]):
        print(f"    {name}: {bbox_min[i]:.3f} ~ {bbox_max[i]:.3f} m  "
              f"(跨度 {span[i]:.3f} m)")

    print(f"\n  完整命令:")
    print(f"  python reconstruct_tsdf.py -i {args.input} \\")
    print(f"      --hand-eye {args.hand_eye} \\")
    print(f"      --no-viz --max-depth {args.max_depth} \\")
    print(f"      --bbox {bbox_min[0]:.3f} {bbox_min[1]:.3f} {bbox_min[2]:.3f} "
          f"{bbox_max[0]:.3f} {bbox_max[1]:.3f} {bbox_max[2]:.3f}")


if __name__ == "__main__":
    main()
