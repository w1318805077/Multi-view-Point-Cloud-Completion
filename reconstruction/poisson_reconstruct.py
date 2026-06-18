#!/usr/bin/env python3
"""Poisson 表面重建 —— 从多视角聚合点云生成水密 mesh。

原理:
  1. 估计点云法向量
  2. Poisson 重建: 解 Poisson 方程拟合隐式表面 → 水密 mesh
  3. 密度过滤: 切除低密度外推区域
  4. 均匀采样 → 完整点云

用法:
  python poisson_reconstruct.py -i captured/ball_clean/concat_pointcloud.ply --obj-name ball
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def estimate_normals_from_depth(pcd, intrinsics, poses, depth_files):
    """从深度图直接计算法向量（比 k-NN 拟合更准）。

    利用深度图的像素邻域结构，在有观测的方向上做叉积求法向。
    对于多帧叠加的 concat 点云，取各帧法向的加权平均。
    """
    # TODO: 对 concat 后的点云，帧来源未知。
    # 先用 k-NN 法代替，后续可以存点云时保留帧来源索引
    return None


def main():
    parser = argparse.ArgumentParser(description="Poisson 表面重建")
    parser.add_argument("-i", "--input", required=True,
                        help="输入点云 ply (如 captured/ball_clean/concat_pointcloud.ply)")
    parser.add_argument("--obj-name", default=None,
                        help="物体名称 (自动从路径提取)")
    parser.add_argument("--depth", type=int, default=8,
                        help="Poisson 八叉树深度 (默认 8, 越大细节越多但越慢)")
    parser.add_argument("--density-quantile", type=float, default=0.1,
                        help="密度过滤分位数 (默认 0.1, 切除密度最低的 10%)")
    parser.add_argument("--num-points", type=int, default=50000,
                        help="采样点数 (默认 50000)")
    parser.add_argument("--radius", nargs=3, type=float, default=None,
                        metavar=("X", "Y", "Z"),
                        help="法向搜索半径 (默认自动)")
    parser.add_argument("--max-nn", type=int, default=30,
                        help="法向估计 k-NN (默认 30)")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[错误] 不存在: {in_path}")
        return

    obj_name = args.obj_name or in_path.parent.name.replace("_clean", "")
    out_dir = in_path.parent

    print("=" * 55)
    print(f"  Poisson 表面重建 — {obj_name}")
    print("=" * 55)

    # ---- 1. 加载点云 ----
    print(f"[1/4] 加载点云: {in_path}")
    pcd = o3d.io.read_point_cloud(str(in_path))
    pts = np.asarray(pcd.points)
    print(f"  输入: {len(pts)} 点")
    print(f"  X: {pts[:,0].min():.3f}~{pts[:,0].max():.3f}")
    print(f"  Y: {pts[:,1].min():.3f}~{pts[:,1].max():.3f}")
    print(f"  Z: {pts[:,2].min():.3f}~{pts[:,2].max():.3f}")

    # ---- 2. 估计法向量 ----
    print(f"\n[2/4] 估计法向量 (k-NN={args.max_nn})...")
    if args.radius is not None:
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=float(np.linalg.norm(args.radius)),
                max_nn=args.max_nn))
    else:
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamKNN(knn=args.max_nn))

    # 统一法向朝向（指向视点中心）
    center = pts.mean(axis=0)
    pcd.orient_normals_towards_camera_location(center + np.array([0, 0, 1.0]))
    print(f"  法向估计完成")

    # ---- 3. Poisson 重建 ----
    print(f"\n[3/4] Poisson 重建 (depth={args.depth})...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=args.depth, width=0, scale=1.1, linear_fit=False
    )
    print(f"  原始 mesh: {len(mesh.vertices)} 顶点, {len(mesh.triangles)} 三角面")

    # 密度过滤: 切除低密度区域（Poisson 会外推到无观测区域）
    densities = np.asarray(densities)
    d_min, d_max = densities.min(), densities.max()
    print(f"  密度范围: {d_min:.4f} ~ {d_max:.4f}")
    threshold = np.quantile(densities, args.density_quantile)
    vertices_to_remove = densities < threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)
    print(f"  密度过滤 (quantile={args.density_quantile}, threshold={threshold:.4f}): "
          f"{len(mesh.vertices)} 顶点, {len(mesh.triangles)} 三角面")

    # ---- 4. 均匀采样点云 ----
    print(f"\n[4/4] 均匀采样 ({args.num_points} 点)...")
    pcd_complete = mesh.sample_points_uniformly(number_of_points=args.num_points)
    print(f"  采样: {len(pcd_complete.points)} 点")

    # ---- 保存 ----
    mesh_path = out_dir / f"poisson_mesh_{obj_name}.ply"
    pcd_path = out_dir / f"poisson_pointcloud_{obj_name}.ply"

    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    o3d.io.write_point_cloud(str(pcd_path), pcd_complete)
    print(f"\n  已保存:")
    print(f"    mesh: {mesh_path}")
    print(f"    点云: {pcd_path}")

    # 密度直方图提示
    print(f"\n[提示] 若结果空洞太多: 减小 --density-quantile (如 0.05)")
    print(f"        若结果外推太多: 增大 --density-quantile (如 0.2)")
    print(f"        细节不够:       增大 --depth (如 9 或 10)")
    print(f"        点数不够:       增大 --num-points")


if __name__ == "__main__":
    main()
