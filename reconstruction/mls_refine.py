#!/usr/bin/env python3
"""深度法向量 + MLS 上采样 —— 提升多帧 concat 的平滑度。

两步:
  1. 从深度图的像素邻域直接算法向量（比 k-NN 准得多），逐帧变换到世界坐标
  2. MLS 上采样: 对每个点沿切平面生成候选点，投影到局部拟合曲面

用法:
  python mls_refine.py -i captured/ball_clean --obj-name ball --hand-eye calib_result/hand_eye_result.json
"""

import argparse, json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R


def compute_normals_from_depth(depth_m, fx, fy, cx, cy):
    """从单帧深度图计算相机坐标系法向量（像素邻域叉积）。

    depth_m: (H, W) float32, 单位 m, 0=无效
    返回: (H, W, 3) 法向量, 无效像素为 [0,0,0]
    """
    h, w = depth_m.shape
    normals = np.zeros((h, w, 3), dtype=np.float32)

    # 像素 → 相机坐标
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64),
                          np.arange(h, dtype=np.float64), indexing='xy')
    x_cam = (uu - cx) * depth_m / fx
    y_cam = (vv - cy) * depth_m / fy
    z_cam = depth_m

    # 右邻: (u+1, v)
    if w > 1:
        dx = x_cam[:, 1:] - x_cam[:, :-1]
        dy = y_cam[:, 1:] - y_cam[:, :-1]
        dz = z_cam[:, 1:] - z_cam[:, :-1]
        # 下邻: (u, v+1)
        dy2 = y_cam[1:, :] - y_cam[:-1, :]
        dz2 = z_cam[1:, :] - z_cam[:-1, :]
        dx2 = x_cam[1:, :] - x_cam[:-1, :]

        # 对每个像素，取右邻和下邻做叉积
        for v_idx in range(h - 1):
            for u_idx in range(w - 1):
                # 检查有效性
                if depth_m[v_idx, u_idx] <= 0:
                    continue
                if depth_m[v_idx, u_idx + 1] <= 0 or depth_m[v_idx + 1, u_idx] <= 0:
                    continue

                v1 = np.array([dx[v_idx, u_idx], dy[v_idx, u_idx], dz[v_idx, u_idx]])
                v2 = np.array([dx2[v_idx, u_idx], dy2[v_idx, u_idx], dz2[v_idx, u_idx]])
                n = np.cross(v1, v2)
                n_len = np.linalg.norm(n)
                if n_len > 1e-10:
                    n = n / n_len
                    # 确保朝向相机 (z < 0 in camera frame)
                    if n[2] > 0:
                        n = -n
                    normals[v_idx, u_idx] = n

    return normals


def backproject_with_normals(depth_files, color_files, robot_poses, T_cam2gripper,
                              fx, fy, cx, cy, depth_min=0.02):
    """逐帧反投影 → 世界坐标 + 深度法向量。"""
    all_pts = []
    all_normals = []
    all_colors = []

    for idx in range(len(depth_files)):
        depth_raw = cv2.imread(str(depth_files[idx]), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth_m = depth_raw.astype(np.float32) / 1000.0
        h, w = depth_m.shape

        # 计算法向量
        normals_cam = compute_normals_from_depth(depth_m, fx, fy, cx, cy)

        # 位姿
        pose = robot_poses[idx]
        t_m = np.array(pose[:3]) / 1000.0
        rot = R.from_euler("xyz", pose[3:], degrees=True)
        T_b2e = np.eye(4)
        T_b2e[:3, :3] = rot.as_matrix()
        T_b2e[:3, 3] = t_m
        T_wc = T_b2e @ T_cam2gripper
        R_wc = T_wc[:3, :3]
        t_wc = T_wc[:3, 3]

        # 有效像素
        valid = (depth_m > depth_min) & np.isfinite(depth_m)
        # 有效法向量 (非零)
        has_normal = np.linalg.norm(normals_cam, axis=2) > 0.5
        valid = valid & has_normal

        if valid.sum() < 100:
            continue

        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64),
                              np.arange(h, dtype=np.float64), indexing='xy')
        z = depth_m[valid]
        x_c = (uu[valid] - cx) * z / fx
        y_c = (vv[valid] - cy) * z / fy
        pts_cam = np.column_stack([x_c, y_c, z])

        # 变换到世界
        pts_world = (R_wc @ pts_cam.T).T + t_wc
        n_world = (R_wc @ normals_cam[valid].T).T

        all_pts.append(pts_world)
        all_normals.append(n_world)

        # 颜色
        color_bgr = cv2.imread(str(color_files[idx]))
        if color_bgr is not None:
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB) / 255.0
            all_colors.append(color_rgb[valid])

        if (idx + 1) % 5 == 0:
            print(f"  {idx+1}/{len(depth_files)} ", end="", flush=True)
    print()

    return all_pts, all_normals, all_colors


def mls_upsample(pts, normals, colors=None, factor=2, radius=0.005, max_nn=20):
    """简易 MLS 上采样: 对每个点沿切平面生成候选点，投影到邻域拟合平面。

    pts: (N, 3) 世界坐标点
    normals: (N, 3) 法向量
    factor: 每个点生成 factor 个候选点
    radius: kd-tree 搜索半径
    """
    if len(pts) < 100:
        return pts, normals, colors

    N = len(pts)
    new_pts = [pts]
    new_normals = [normals]
    if colors is not None:
        new_colors = [colors]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    for _ in range(factor - 1):
        # 对每个点，在切平面内随机偏移半径 radius
        offsets = np.random.randn(N, 3).astype(np.float32)
        # 投影到切平面: offset - (offset·n)*n
        dots = np.sum(offsets * normals, axis=1, keepdims=True)
        offsets_tangent = offsets - dots * normals
        offsets_norm = np.linalg.norm(offsets_tangent, axis=1, keepdims=True)
        offsets_norm[offsets_norm < 1e-10] = 1.0
        offsets_tangent = offsets_tangent / offsets_norm * (radius * np.random.uniform(0.3, 1.0, (N, 1)))

        candidates = pts + offsets_tangent

        # 每个候选点投影到邻域的加权平均平面
        projected = np.zeros_like(candidates)
        proj_normals = np.zeros_like(normals)
        for i in range(N):
            _, nn_idx, _ = kdtree.search_knn_vector_3d(candidates[i], max_nn)
            if len(nn_idx) < 3:
                projected[i] = pts[i]
                proj_normals[i] = normals[i]
                continue
            # 加权平均（距离倒数加权）
            neighbors = pts[nn_idx]
            nbr_normals = normals[nn_idx]
            dists = np.linalg.norm(neighbors - candidates[i], axis=1)
            weights = 1.0 / (dists + 1e-6)
            weights /= weights.sum()
            proj_normals[i] = (nbr_normals * weights[:, None]).sum(axis=0)
            proj_n_len = np.linalg.norm(proj_normals[i])
            if proj_n_len > 1e-10:
                proj_normals[i] /= proj_n_len

            # 投影到加权平面: p + ((neighbor_center - p)·n)*n
            center = (neighbors * weights[:, None]).sum(axis=0)
            d = np.dot(center - candidates[i], proj_normals[i])
            projected[i] = candidates[i] + proj_normals[i] * d

        new_pts.append(projected)
        new_normals.append(proj_normals)
        if colors is not None:
            new_colors.append(colors)

    merged_pts = np.concatenate(new_pts, axis=0)
    merged_normals = np.concatenate(new_normals, axis=0)
    if colors is not None:
        merged_colors = np.concatenate(new_colors, axis=0)
    else:
        merged_colors = None

    return merged_pts, merged_normals, merged_colors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="分割后的数据目录")
    parser.add_argument("--obj-name", required=True)
    parser.add_argument("--hand-eye", required=True)
    parser.add_argument("--voxel", type=float, default=0.002, help="合并后降采样 (m)")
    parser.add_argument("--mls-factor", type=int, default=2, help="MLS 上采样倍数")
    parser.add_argument("--mls-radius", type=float, default=0.005, help="MLS 扰动半径 (m)")
    parser.add_argument("--poisson-depth", type=int, default=8, help="Poisson 八叉树深度")
    parser.add_argument("--density-quantile", type=float, default=0.1)
    parser.add_argument("--num-points", type=int, default=50000)
    parser.add_argument("--skip-poisson", action="store_true", help="跳过 Poisson，只输出 MLS 点云")
    args = parser.parse_args()

    data_dir = Path(args.input)
    obj_name = args.obj_name

    color_files = sorted(data_dir.glob("color_*.png"))
    depth_files = sorted(data_dir.glob("depth_*.png"))

    with open(data_dir / "intrinsics.json") as f:
        intr = json.load(f)
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]

    robot_poses = np.load(data_dir / "robot_poses.npy")

    with open(args.hand_eye) as f:
        he = json.load(f)
    T_cam2gripper = np.linalg.inv(np.array(he["T_gripper_cam"]["matrix"]))

    print("=" * 55)
    print(f"  深度法向量 + MLS 上采样 — {obj_name}")
    print("=" * 55)

    # ---- 1. 逐帧反投影 + 深度法向量 ----
    print(f"\n[1/3] 深度法向量 ({len(depth_files)} 帧)...")
    all_pts, all_normals, all_colors = backproject_with_normals(
        depth_files, color_files, robot_poses, T_cam2gripper, fx, fy, cx, cy)

    pts_all = np.concatenate(all_pts, axis=0)
    normals_all = np.concatenate(all_normals, axis=0)
    if all_colors:
        colors_all = np.concatenate(all_colors, axis=0)
    else:
        colors_all = None
    print(f"  合并: {len(pts_all)} 点")

    # 体素降采样 (保留每体素内法向最一致的点)
    if args.voxel > 0:
        grid = np.floor(pts_all / args.voxel).astype(np.int64)
        _, unique_idx, counts = np.unique(grid, axis=0, return_index=True, return_counts=True)
        pts_all = pts_all[unique_idx]
        normals_all = normals_all[unique_idx]
        if colors_all is not None:
            colors_all = colors_all[unique_idx]
        print(f"  降采样 (voxel={args.voxel*1000:.0f}mm): {len(pts_all)} 点")

    # ---- 2. MLS 上采样 ----
    print(f"\n[2/3] MLS 上采样 (factor={args.mls_factor}, radius={args.mls_radius*1000:.1f}mm)...")
    pts_mls, normals_mls, colors_mls = mls_upsample(
        pts_all, normals_all, colors_all,
        factor=args.mls_factor, radius=args.mls_radius
    )
    print(f"  MLS 后: {len(pts_mls)} 点")

    # 构建带法向的点云
    pcd_mls = o3d.geometry.PointCloud()
    pcd_mls.points = o3d.utility.Vector3dVector(pts_mls)
    pcd_mls.normals = o3d.utility.Vector3dVector(normals_mls)
    if colors_mls is not None:
        pcd_mls.colors = o3d.utility.Vector3dVector(colors_mls)

    # 保存 MLS 点云
    mls_path = data_dir / f"mls_pointcloud_{obj_name}.ply"
    o3d.io.write_point_cloud(str(mls_path), pcd_mls)
    print(f"  MLS 点云: {mls_path}")

    if args.skip_poisson:
        print("\n[跳过] Poisson")
        return

    # ---- 3. Poisson (用改进法向) ----
    print(f"\n[3/3] Poisson 重建 (depth={args.poisson_depth})...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_mls, depth=args.poisson_depth, width=0, scale=1.1, linear_fit=False
    )
    print(f"  原始 mesh: {len(mesh.vertices)} 顶点, {len(mesh.triangles)} 面")

    densities = np.asarray(densities)
    threshold = np.quantile(densities, args.density_quantile)
    mesh.remove_vertices_by_mask(densities < threshold)
    print(f"  密度过滤 (q={args.density_quantile}): {len(mesh.vertices)} 顶点, {len(mesh.triangles)} 面")

    pcd_out = mesh.sample_points_uniformly(number_of_points=args.num_points)

    mesh_path = data_dir / f"mls_poisson_mesh_{obj_name}.ply"
    pcd_path = data_dir / f"mls_poisson_pointcloud_{obj_name}.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    o3d.io.write_point_cloud(str(pcd_path), pcd_out)

    print(f"\n  已保存:")
    print(f"    mesh: {mesh_path}")
    print(f"    点云: {pcd_path}")
    print(f"    (对比时 path: {pcd_path})")


if __name__ == "__main__":
    main()
