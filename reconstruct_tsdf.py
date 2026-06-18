#!/usr/bin/env python3
"""
TSDF 点云重建脚本
=================
从已保存的 RGBD 帧 + 机械臂位姿 + 手眼标定结果进行 TSDF 重建。

输入 (由 capture_rgbd.py 生成):
  color_xxx.png / depth_xxx.png     # 多视角 RGBD 帧
  intrinsics.json                   # 相机内参
  robot_poses.npy  (或 poses.npy)   # 位姿数据

位姿计算:
  机械臂模式: robot_poses.npy → (N,6) [x,y,z,rx,ry,rz] mm/deg
             T_base_to_cam = pose_to_matrix(pose) @ T_gripper_cam
             T_gripper_cam 从 --hand-eye JSON 文件读取
  转台模式:   直接使用 poses.npy (4x4 矩阵)

用法:
  python reconstruct_tsdf.py -i captured/scan \\
      --hand-eye calib_result/hand_eye_result.json

  python reconstruct_tsdf.py -i captured/scan \\
      --hand-eye calib_result/hand_eye_result.json --icp-refine

依赖:
  pip install open3d opencv-python scipy
"""

import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R


# ============================================================
# 数据加载
# ============================================================

def load_dataset(data_dir, hand_eye_path=None, icp_refine=False, icp_voxel=0.01):
    data_dir = Path(data_dir)

    # 帧文件
    color_files = sorted(data_dir.glob("color_*.png"))
    depth_files = sorted(data_dir.glob("depth_*.png"))
    if not color_files:
        raise FileNotFoundError(f"未找到 color_*.png: {data_dir}")
    rgbd_list = list(zip(color_files, depth_files))

    # 内参
    with open(data_dir / "intrinsics.json") as f:
        intr = json.load(f)
    intrinsics = o3d.camera.PinholeCameraIntrinsic(
        intr["width"], intr["height"],
        intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    )

    # 位姿
    robot_poses_path = data_dir / "robot_poses.npy"
    poses_path = data_dir / "poses.npy"

    if robot_poses_path.exists():
        # 机械臂模式: (N, 6) [x,y,z,rx,ry,rz] mm/deg
        robot_poses = np.load(robot_poses_path)
        print(f"[数据] {len(rgbd_list)} 帧 (机械臂模式)")

        # 加载手眼标定
        T_gripper_cam = np.eye(4)
        if hand_eye_path:
            he_path = Path(hand_eye_path)
            with open(he_path) as f:
                he = json.load(f)
            T_gripper_cam = np.array(he["T_gripper_cam"]["matrix"])
            print(f"  手眼标定: {he_path}")
            print(f"  T_gripper_cam 平移: [{T_gripper_cam[0,3]:.4f}, "
                  f"{T_gripper_cam[1,3]:.4f}, {T_gripper_cam[2,3]:.4f}] m")
            print(f"  标定方法: {he.get('best_method', 'N/A')}")
            print(f"  标定板位置 std: {he.get('metrics',{}).get('board_std_m',0)*1000:.2f} mm")
        else:
            print("  [警告] 未提供手眼标定结果，假设相机即末端")

        # 转换位姿: robot_pose [mm/deg] → T_base_to_ee, 然后 × T_gripper_cam
        poses = _convert_robot_poses(robot_poses, T_gripper_cam)
        print(f"  相机位姿: (N, 4, 4) 由 robot_poses @ T_gripper_cam 计算")

    elif poses_path.exists():
        poses = np.load(poses_path)
        print(f"[数据] {len(rgbd_list)} 帧 (转台模式)")
        print(f"  [注意] 使用理想化转台位姿")
    else:
        raise FileNotFoundError(f"未找到 robot_poses.npy 或 poses.npy")

    if poses.shape[0] != len(rgbd_list):
        raise ValueError(
            f"位姿 ({poses.shape[0]}) 与帧 ({len(rgbd_list)}) 不匹配"
        )

    # 诊断位姿 (总是输出)
    print(f"\n[诊断] 初始位姿检查:")
    _diagnose_poses(poses)

    # ICP / Pose Graph 精化
    if icp_refine:
        print(f"\n[ICP] Pose Graph 优化 (voxel={icp_voxel*1000:.0f}mm)...")
        poses = _refine_poses_icp(rgbd_list, intrinsics, poses, icp_voxel)

    print(f"[内参] fx={intr['fx']:.2f}, fy={intr['fy']:.2f}")
    return rgbd_list, intrinsics, poses


def _convert_robot_poses(robot_poses, T_gripper_cam):
    """
    将 (N,6) [x,y,z,rx,ry,rz] mm/deg → (N,4,4) T_base_to_cam 矩阵。

    T_base_to_cam = T_base_to_ee @ T_gripper_cam
    其中 T_base_to_ee = pose_to_matrix(pose) (平移 m)
    """
    n = robot_poses.shape[0]
    cam_poses = np.zeros((n, 4, 4))
    for i in range(n):
        pose = robot_poses[i]
        t_m = np.array(pose[:3]) / 1000.0
        rot = R.from_euler("xyz", pose[3:], degrees=True)
        T_b2e = np.eye(4)
        T_b2e[:3, :3] = rot.as_matrix()
        T_b2e[:3, 3] = t_m
        cam_poses[i] = T_b2e @ T_gripper_cam
    return cam_poses


# ============================================================
# 位姿诊断
# ============================================================

def _diagnose_poses(poses):
    """打印位姿信息：中心、跨度、相邻距离、覆盖范围"""
    n = len(poses)
    centers = np.array([poses[i][:3, 3] for i in range(n)])
    print(f"  帧数: {n}")
    print(f"  相机中心范围:")
    for axis, name in enumerate(["X", "Y", "Z"]):
        print(f"    {name}: {centers[:, axis].min():.3f} ~ {centers[:, axis].max():.3f} m")
    span = centers.max(axis=0) - centers.min(axis=0)
    print(f"  跨度: X={span[0]:.3f} Y={span[1]:.3f} Z={span[2]:.3f} m")
    print(f"  相邻帧间距 (相机中心):")
    for i in range(1, n):
        d = np.linalg.norm(centers[i] - centers[i - 1])
        print(f"    {i-1}→{i}: {d*1000:.0f} mm")


def _draw_trajectory(poses, title="Camera Trajectory"):
    """用 matplotlib 绘制相机轨迹（2D 投影 + 3D 静态图，不依赖 Open3D GUI）"""
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    n = len(poses)
    centers = np.array([poses[i][:3, 3] for i in range(n)])

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(title, fontsize=14)

    # --- 3D 图 ---
    ax = fig.add_subplot(1, 2, 1, projection='3d')
    ax.plot(centers[:, 0], centers[:, 1], centers[:, 2],
            'o-', color='tab:orange', linewidth=2, markersize=8, zorder=5)
    ax.scatter(*centers[0], c='red', s=120, marker='s', zorder=10, label='Start')
    ax.scatter(*centers[-1], c='green', s=120, marker='s', zorder=10, label='End')
    for i in range(n):
        ax.text(centers[i, 0], centers[i, 1], centers[i, 2], f' {i}', fontsize=9)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.legend()
    ax.set_title("3D Trajectory")

    # --- XY 俯视 ---
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(centers[:, 0], centers[:, 1], 'o-', color='tab:blue', linewidth=2, markersize=8)
    ax2.scatter(*centers[0, :2], c='red', s=80, marker='s', label='Start')
    ax2.scatter(*centers[-1, :2], c='green', s=80, marker='s', label='End')
    for i in range(n):
        ax2.annotate(str(i), (centers[i, 0], centers[i, 1]),
                     textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.set_title("Top-down (XY)")
    ax2.set_aspect('equal')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ============================================================
# ICP 位姿精化 (Pose Graph)
# ============================================================

def _make_pcd(rgbd, intrinsics):
    """纯 numpy 建点云 → Open3D，避免 create_from_rgbd_image 卡死"""
    dep = np.ascontiguousarray(np.asarray(rgbd.depth))
    col = np.asarray(rgbd.color)
    h, w = dep.shape
    fx, fy = intrinsics.intrinsic_matrix[0, 0], intrinsics.intrinsic_matrix[1, 1]
    cx, cy = intrinsics.intrinsic_matrix[0, 2], intrinsics.intrinsic_matrix[1, 2]

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64),
                          np.arange(h, dtype=np.float64), indexing='xy')
    valid = (dep > 0) & np.isfinite(dep)
    if not valid.any():
        return None
    z = dep[valid]
    x = (uu[valid] - cx) * z / fx
    y = (vv[valid] - cy) * z / fy
    pts = np.column_stack([x, y, z])
    keep = np.all(np.isfinite(pts), axis=1)
    pts = np.ascontiguousarray(pts[keep])
    cols = np.ascontiguousarray(col[valid][keep].astype(np.float64) / 255.0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    return pcd


def _refine_poses_icp(rgbd_list, intrinsics, init_poses, voxel_size=0.01):
    """
    Pose Graph 全局优化 → 逐帧 ICP 精化。
    先生成降采样点云 → 建 Pose Graph (相邻边 + 闭环) → 优化。
    """
    import sys, time

    n = len(rgbd_list)
    print(f"  [1/3] 生成降采样点云 (voxel={voxel_size*1000:.0f}mm)...", flush=True)

    sys.stdout.write("    "); sys.stdout.flush()

    pcds_full = []
    for idx in range(n):
        color_path, depth_path = rgbd_list[idx]
        sys.stdout.write(f"{idx+1} "); sys.stdout.flush()

        rgbd = _load_rgbd_frame(str(color_path), str(depth_path), depth_max=3.0)
        rgbd = _preprocess_rgbd(rgbd, depth_min=0.05, depth_max=3.0)  # 与 TSDF 保持一致

        # 检查深度是否全空
        dep = np.asarray(rgbd.depth)
        if np.count_nonzero(dep > 0) < 100:
            sys.stdout.write("(空) "); sys.stdout.flush()
            pcds_full.append(o3d.geometry.PointCloud())  # placeholder
            continue

        # 先缩放再建点云，大幅减少点数
        h, w = dep.shape
        if w > 400:
            s = 400.0 / w
            nw, nh = 400, int(h * s)
            rgbd = _resize_rgbd(rgbd, nw, nh)
            intr = o3d.camera.PinholeCameraIntrinsic(
                nw, nh,
                intrinsics.intrinsic_matrix[0, 0] * s,
                intrinsics.intrinsic_matrix[1, 1] * s,
                intrinsics.intrinsic_matrix[0, 2] * s,
                intrinsics.intrinsic_matrix[1, 2] * s,
            )
        else:
            intr = intrinsics

        pcd = _make_pcd(rgbd, intr)
        if pcd is None or len(pcd.points) == 0:
            sys.stdout.write("(空pcd) "); sys.stdout.flush()
            pcds_full.append(o3d.geometry.PointCloud())
            continue
        pcds_full.append(pcd.voxel_down_sample(voxel_size))

    sys.stdout.write("\n"); sys.stdout.flush()

    # 检查是否有足够的有效点云
    valid_indices = [i for i, p in enumerate(pcds_full) if len(p.points) > 0]
    if len(valid_indices) < 2:
        print("  [跳过] ICP: 有效点云不足2帧，返回原始位姿", flush=True)
        return init_poses
    if len(valid_indices) < n:
        print(f"  [警告] {n - len(valid_indices)} 帧无有效点云，已跳过", flush=True)

    sys.stdout.write("\n"); sys.stdout.flush()

    # Pose Graph
    print(f"  [2/3] 构建 Pose Graph...", flush=True)
    pose_graph = o3d.pipelines.registration.PoseGraph()
    for i in range(n):
        pose_graph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(init_poses[i])
        )

    # 相邻帧边
    info_mat = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        pcds_full[0], pcds_full[1], voxel_size * 2, init_poses[0]
    )
    for i in range(n - 1):
        t_init = np.linalg.inv(init_poses[i]) @ init_poses[i + 1]
        sys.stdout.write(f"    邻边 {i}→{i+1} "); sys.stdout.flush()
        result = o3d.pipelines.registration.registration_icp(
            pcds_full[i + 1], pcds_full[i],
            max_correspondence_distance=voxel_size * 3,
            init=t_init,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                i, i + 1, result.transformation, info_mat, uncertain=False
            )
        )
        sys.stdout.write(f"fitness={result.fitness:.2f} rmse={result.inlier_rmse*1000:.1f}mm\n"); sys.stdout.flush()

    # 尝试闭环检测 (首尾帧)
    t_loop = np.linalg.inv(init_poses[-1]) @ init_poses[0]
    dist = np.linalg.norm(init_poses[-1][:3, 3] - init_poses[0][:3, 3])
    if dist < 0.5 and n >= 4:
        sys.stdout.write(f"    闭环 {n-1}→0 (dist={dist*1000:.0f}mm) "); sys.stdout.flush()
        result_loop = o3d.pipelines.registration.registration_icp(
            pcds_full[0], pcds_full[-1],
            max_correspondence_distance=voxel_size * 5,
            init=t_loop,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        if result_loop.fitness > 0.3:
            pose_graph.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    n - 1, 0, result_loop.transformation, info_mat, uncertain=True
                )
            )
            sys.stdout.write(f"fitness={result_loop.fitness:.2f}\n"); sys.stdout.flush()
        else:
            sys.stdout.write(f"跳过(低重叠)\n"); sys.stdout.flush()

    # 优化
    print(f"  [3/3] Pose Graph 优化...", flush=True)
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=voxel_size * 5,
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option,
    )

    refined = np.array([n.pose for n in pose_graph.nodes])

    # 打印优化前后对比
    for i in range(n):
        d = np.linalg.inv(init_poses[i]) @ refined[i]
        rot_err = np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))
        t_err = np.linalg.norm(d[:3, 3]) * 1000
        print(f"    帧{i}: ΔR={np.degrees(rot_err):.2f}° ΔT={t_err:.1f}mm")

    return refined


# ============================================================
# RGBD 加载
# ============================================================

def _load_rgbd_frame(color_path, depth_path, depth_max=3.0):
    """加载一帧 RGBD：读取 PNG，mm→m 转换，创建 Open3D RGBDImage。"""
    color_bgr = cv2.imread(color_path)
    if color_bgr is None:
        raise FileNotFoundError(f"无法读取 color: {color_path}")
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(f"无法读取 depth: {depth_path}")

    # depth PNG 以 mm 保存（16-bit），转为 float32 单位 m
    depth_m = depth_raw.astype(np.float32) / 1000.0

    # 钳制: 剔除 0 和超范围值
    depth_m[(depth_m <= 0) | (depth_m > depth_max)] = 0.0

    depth_m = np.ascontiguousarray(depth_m)
    color_rgb = np.ascontiguousarray(color_rgb)

    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(color_rgb),
        o3d.geometry.Image(depth_m),
        depth_scale=1.0,
        depth_trunc=depth_max,
        convert_rgb_to_intensity=False,
    )


def _filter_depth(depth_m, ksize=5):
    """深度图降噪：中值滤波去飞点 + 保留边缘"""
    dep = np.asarray(depth_m).copy()
    # 使用 float32 直接做中值滤波，避免 uint16 类型转换溢出
    dep_m = (np.clip(dep, 0.001, 10.0) * 1000).astype(np.float32)
    dep_m = cv2.medianBlur(dep_m, ksize)
    out = dep_m / 1000.0
    out[dep <= 0] = 0.0
    return out


def _preprocess_rgbd(rgbd, depth_min=0.1, depth_max=2.0):
    depth_np = _filter_depth(np.asarray(rgbd.depth))
    color_np = np.asarray(rgbd.color)
    mask = (depth_np <= depth_min) | ~np.isfinite(depth_np)
    depth_np[mask] = 0.0
    color_np[mask] = 0
    depth_np = np.ascontiguousarray(depth_np)
    color_np = np.ascontiguousarray(color_np)
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(color_np),
        o3d.geometry.Image(depth_np),
        depth_scale=1.0, depth_trunc=depth_max,
        convert_rgb_to_intensity=False
    )


def _resize_rgbd(rgbd, new_w, new_h):
    color = np.asarray(rgbd.color)
    depth = np.asarray(rgbd.depth)
    color_rs = cv2.resize(color, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    depth_rs = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    color_rs = np.ascontiguousarray(color_rs)
    depth_rs = np.ascontiguousarray(depth_rs)
    # depth_trunc 留足够大，缩放后实际由预处理阶段的钳制控制
    max_val = depth_rs[depth_rs > 0].max() if (depth_rs > 0).any() else 3.0
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(color_rs),
        o3d.geometry.Image(depth_rs),
        depth_scale=1.0, depth_trunc=max(max_val + 0.5, 3.0),
        convert_rgb_to_intensity=False
    )


# ============================================================
# TSDF 体积融合
# ============================================================

def reconstruct(rgbd_list, intrinsics, poses,
                voxel_length=0.005, sdf_trunc=0.02,
                depth_min=0.1, max_depth=2.0, verbose=True):
    """
    标准 TSDF 体积融合 (UniformTSDFVolume)

    Open3D 官方流程:
      RGBD 帧 → _load_rgbd_frame (mm→m)
              → _preprocess_rgbd (中值滤波 + 深度钳制)
              → UniformTSDFVolume.integrate(extrinsic = inv(T_world_cam))
              → extract_triangle_mesh → sample_points_uniformly

    注意: intel graphics 模式下，TSDF integrate 完全走 CPU，
    不会触发 GPU 相关崩溃，Linux 下稳定。
    """
    import sys, time

    n = len(rgbd_list)
    sdf_trunc_actual = max(sdf_trunc, voxel_length * 4)

    # ---- 计算场景包围盒 ----
    centers = np.array([poses[i][:3, 3] for i in range(n)])
    scene_min = centers.min(axis=0) - max_depth
    scene_max = centers.max(axis=0) + max_depth
    scene_origin = scene_min
    scene_length = max((scene_max - scene_min).max(), 0.5)

    # 分辨率 = 边长 / 体素尺寸，上限 512 避免 OOM
    resolution = min(int(np.ceil(scene_length / voxel_length)), 512)

    print(f"  [TSDF] {n} 帧, 体素={voxel_length*1000:.0f}mm, "
          f"sdf={sdf_trunc_actual*1000:.0f}mm", flush=True)
    print(f"    包围盒: 原点=[{scene_origin[0]:.2f},{scene_origin[1]:.2f},{scene_origin[2]:.2f}] "
          f"边长={scene_length:.2f}m, {resolution}³", flush=True)

    # ---- 创建 TSDF 体积 ----
    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=scene_length,
        resolution=resolution,
        sdf_trunc=sdf_trunc_actual,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=scene_origin,
    )

    # ---- 逐帧融合 ----
    n_integrated = 0
    for idx in range(n):
        t0 = time.time()
        color_path, depth_path = rgbd_list[idx]
        sys.stdout.write(f"  [{idx+1}/{n}] "); sys.stdout.flush()

        # 加载 RGBD
        rgbd = _load_rgbd_frame(str(color_path), str(depth_path), depth_max=max_depth)

        # 预处理: 中值滤波 + 钳制
        rgbd = _preprocess_rgbd(rgbd, depth_min=depth_min, depth_max=max_depth)

        # 缩放
        h, w = np.asarray(rgbd.depth).shape
        TARGET_W = 640
        if w > TARGET_W:
            s = TARGET_W / w
            nw, nh = TARGET_W, int(h * s)
            rgbd = _resize_rgbd(rgbd, nw, nh)
            intr = o3d.camera.PinholeCameraIntrinsic(
                nw, nh,
                intrinsics.intrinsic_matrix[0, 0] * s,
                intrinsics.intrinsic_matrix[1, 1] * s,
                intrinsics.intrinsic_matrix[0, 2] * s,
                intrinsics.intrinsic_matrix[1, 2] * s,
            )
        else:
            nw, nh = w, h
            intr = intrinsics

        # integrate 需要 extrinsic = T_cam_world = inv(T_world_cam)
        extrinsic = np.linalg.inv(poses[idx])
        volume.integrate(rgbd, intr, extrinsic)
        n_integrated += 1

        dt = time.time() - t0
        sys.stdout.write(f"OK {nw}x{nh} {dt:.1f}s\n"); sys.stdout.flush()

    print(f"  融合完成: {n_integrated}/{n} 帧", flush=True)

    # ---- 提取 Mesh ----
    print("  提取 mesh ...", flush=True)
    mesh = volume.extract_triangle_mesh()
    if mesh.is_empty():
        raise RuntimeError("TSDF Mesh 为空。检查位姿/标定/深度。")
    print(f"  Mesh: {len(mesh.vertices):,} 顶点, {len(mesh.triangles):,} 三角面", flush=True)

    # ---- Mesh → 点云 ----
    n_pts = min(len(mesh.vertices) * 3, 300000)
    pcd = mesh.sample_points_uniformly(n_pts)
    print(f"  PCD: {len(pcd.points):,} 点", flush=True)
    return pcd, mesh


# ============================================================
# 后处理
# ============================================================

def postprocess_pcd(pcd, voxel_size=0.002):
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=2.0)
    return pcd.voxel_down_sample(voxel_size)


# ============================================================
# 主流程
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="TSDF 点云重建 (支持手眼标定)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python reconstruct_tsdf.py -i captured/scan \\
      --hand-eye calib_result/hand_eye_result.json
  python reconstruct_tsdf.py -i captured/scan \\
      --hand-eye calib_result/hand_eye_result.json --icp-refine
  python reconstruct_tsdf.py -i captured/scan
        """
    )
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--hand-eye", default=None,
                        help="手眼标定结果 JSON 文件")
    parser.add_argument("--voxel", type=float, default=0.005)
    parser.add_argument("--sdf-trunc", type=float, default=0.02)
    parser.add_argument("--depth-min", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=3.0)
    parser.add_argument("--icp-refine", action="store_true")
    parser.add_argument("--icp-voxel", type=float, default=0.01)
    parser.add_argument("--postprocess", action="store_true")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--draw-trajectory", action="store_true",
                        help="仅可视化轨迹并退出")
    args = parser.parse_args()

    data_dir = args.input
    output_dir = args.output or data_dir

    print("=" * 55)
    print("  TSDF 点云重建")
    print("=" * 55)

    # 1. 加载
    print("\n[1/4] 加载数据...")
    rgbd_list, intrinsics, poses = load_dataset(
        data_dir,
        hand_eye_path=args.hand_eye,
        icp_refine=args.icp_refine,
        icp_voxel=args.icp_voxel,
    )

    if args.draw_trajectory:
        _draw_trajectory(poses, title="Camera Trajectory")
        return

    # 2. 轨迹可视化
    if not args.no_viz:
        print(f"\n[轨迹] 相机轨迹可视化 (关闭窗口继续)...")
        _draw_trajectory(poses, title="Camera Trajectory")

    # 3. TSDF
    print(f"\n[3/4] TSDF 融合 "
          f"(体素={args.voxel*1000:.1f}mm, 截断={args.sdf_trunc*1000:.1f}mm)...")
    pcd, mesh = reconstruct(
        rgbd_list, intrinsics, poses,
        voxel_length=args.voxel,
        sdf_trunc=args.sdf_trunc,
        depth_min=args.depth_min,
        max_depth=args.max_depth,
    )

    # 4. 后处理
    if args.postprocess:
        print("\n[4/4] 后处理...")
        pcd = postprocess_pcd(pcd)
    else:
        print("\n[4/4] 跳过后处理")

    # 5. 保存
    print(f"\n[5/5] 保存到 {output_dir}...")
    output_dir = Path(output_dir)
    o3d.io.write_point_cloud(str(output_dir / "complete_pointcloud.ply"), pcd)
    if len(mesh.vertices) > 0:
        o3d.io.write_triangle_mesh(str(output_dir / "tsdf_mesh.ply"), mesh)
        print(f"  Mesh: {len(mesh.vertices):,} 顶点, {len(mesh.triangles):,} 三角面")
    print(f"  点云: {len(pcd.points):,} 点")

    if not args.no_viz:
        print("\n[可视化]")
        o3d.visualization.draw_geometries(
            [pcd], window_name="TSDF Complete Point Cloud",
            width=1024, height=768,
        )

    print("\n[完成]")


if __name__ == "__main__":
    main()
