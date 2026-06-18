#!/usr/bin/env python3
"""
点云质量检查脚本
================
用法:
  python check_pcd.py <ply文件路径>
  python check_pcd.py captured/my_scan/complete_pointcloud.ply
  python check_pcd.py captured/my_scan/complete_pointcloud.ply --save-img report.png

输出:
  - 终端: 点数、包围盒、密度、颜色统计
  - 图片: 6 面板联排 (真彩色3D、Z高度、俯视、密度热力、侧视、径向分布)
"""

import sys, argparse
import numpy as np
from pathlib import Path


# ============================================================
# PLY 读取 (支持 binary little-endian)
# ============================================================
def read_ply(path):
    with open(path, 'rb') as f:
        hdr = b""
        while True:
            line = f.readline()
            hdr += line
            if not line or line.strip() == b"end_header":
                break
        offset = f.tell()

    hdr_str = hdr.decode()
    n_verts = int([l for l in hdr_str.split('\n') if "element vertex" in l][0].split()[-1])

    props = []
    for line in hdr_str.split('\n'):
        if line.startswith('property '):
            _, dtype, name = line.split()
            m = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
                 'uchar': 'u1', 'uint8': 'u1', 'uint': 'u4', 'int': 'i4'}
            props.append((name, m.get(dtype, 'f4')))

    dt = np.dtype(props)
    data = np.fromfile(path, dtype=dt, offset=offset)

    xyz = [k for k in dt.names if k in ('x', 'y', 'z')]
    # 匹配 RGB 颜色字段 (支持 r/g/b, red/green/blue, R/G/B, nx/ny/nz-normal 会被排除)
    rgb_candidates = {
        'r': 'r', 'R': 'R',
        'red': 'red', 'Red': 'Red', 'RED': 'RED',
    }
    g_candidates = {
        'g': 'g', 'G': 'G',
        'green': 'green', 'Green': 'Green', 'GREEN': 'GREEN',
    }
    b_candidates = {
        'b': 'b', 'B': 'B',
        'blue': 'blue', 'Blue': 'Blue', 'BLUE': 'BLUE',
    }
    r_field = next((k for k in dt.names if k in rgb_candidates), None)
    g_field = next((k for k in dt.names if k in g_candidates), None)
    b_field = next((k for k in dt.names if k in b_candidates), None)
    if len(xyz) < 3:
        raise ValueError(f"PLY needs x,y,z fields, got: {dt.names}")

    pts = np.column_stack([data[k] for k in xyz])
    if r_field and g_field and b_field:
        colors = np.column_stack([data[r_field], data[g_field], data[b_field]]).astype(float)
        if colors.max() > 1.0:
            colors /= 255.0
    else:
        colors = None

    return pts, colors


# ============================================================
# 统计
# ============================================================
def report(pts, colors):
    lines = []
    lines.append("=" * 60)
    lines.append("  点云质量报告")
    lines.append("=" * 60)

    lines.append(f"\n  总点数: {len(pts):,}")

    # 包围盒
    lines.append("\n  包围盒:")
    span = pts.max(axis=0) - pts.min(axis=0)
    for a, name in enumerate("XYZ"):
        lines.append(f"    {name}: [{pts[:,a].min():.4f}, {pts[:,a].max():.4f}]  "
                      f"span={span[a]:.4f}m")
    lines.append(f"  体积 (bbox): {span.prod():.3f} m³")

    # 颜色统计
    if colors is not None:
        lines.append("\n  颜色 (RGB, 0-1):")
        for i, ch in enumerate("RGB"):
            lines.append(f"    {ch}: μ={colors[:,i].mean():.3f}  "
                          f"σ={colors[:,i].std():.3f}  "
                          f"[{colors[:,i].min():.2f}, {colors[:,i].max():.2f}]")

    # 点距离中心分布
    center = pts.mean(axis=0)
    dists = np.linalg.norm(pts - center, axis=1)
    lines.append(f"\n  到中心距离: min={dists.min():.2f}m  "
                  f"max={dists.max():.2f}m  "
                  f"mean={dists.mean():.2f}m  "
                  f"median={np.median(dists):.2f}m")

    # 体素密度
    voxel = 0.005
    vox_idx = np.floor((pts - pts.min(axis=0)) / voxel).astype(np.int64)
    grid_size = vox_idx.max(axis=0) - vox_idx.min(axis=0) + 1
    stride = grid_size[1] * grid_size[2]
    flat = vox_idx[:,0] * stride + vox_idx[:,1] * grid_size[2] + vox_idx[:,2]
    n_occupied = len(np.unique(flat))
    total_voxels = grid_size.prod()
    lines.append(f"\n  体素密度 (voxel={voxel*1000:.0f}mm):")
    lines.append(f"    占用体素: {n_occupied:,} / {total_voxels:,} ({n_occupied/total_voxels*100:.2f}%)")
    lines.append(f"    平均点/体素: {len(pts)/n_occupied:.1f}")
    lines.append(f"    网格分辨率: {grid_size[0]}×{grid_size[1]}×{grid_size[2]}")

    # 质量评分 (粗略)
    score = 100
    if len(pts) < 1000: score -= 40
    if n_occupied / total_voxels < 1e-6: score -= 10
    if colors is not None and (colors.std(axis=0) < 0.02).any(): score -= 30  # 几乎无颜色变化
    lines.append(f"\n  质量评分: {score}/100 (粗略)")

    return "\n".join(lines)


# ============================================================
# 可视化
# ============================================================
def visualize(pts, colors, out_img=None):
    import matplotlib
    matplotlib.use("Agg" if out_img else "TkAgg")
    import matplotlib.pyplot as plt

    N_SAMPLE = 25000
    if len(pts) > N_SAMPLE:
        idx = np.random.choice(len(pts), N_SAMPLE, replace=False)
        ps = pts[idx]
        cs = colors[idx] if colors is not None else None
    else:
        ps, cs = pts, colors

    if cs is None:
        cs = np.full((len(ps), 3), 0.6)

    z_norm = (ps[:,2] - ps[:,2].min()) / (ps[:,2].max() - ps[:,2].min() + 1e-8)

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f"Point Cloud Quality ({len(pts):,} pts)", fontsize=14, fontweight='bold')

    # (a) 3D 真彩色
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.scatter(ps[:,0], ps[:,1], ps[:,2], c=cs, s=0.3, alpha=0.6)
    ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")
    ax1.set_title("3D True Color")

    # (b) 3D Z 高度着色
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    sp2 = ax2.scatter(ps[:,0], ps[:,1], ps[:,2], c=z_norm, s=0.3, alpha=0.6, cmap='jet')
    ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Z")
    ax2.set_title("3D Z-height Colormap")
    plt.colorbar(sp2, ax=ax2, shrink=0.5)

    # (c) XY 俯视
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.scatter(ps[:,0], ps[:,1], c=cs, s=0.5, alpha=0.5)
    ax3.set_xlabel("X(m)"); ax3.set_ylabel("Y(m)")
    ax3.set_aspect('equal'); ax3.set_title("XY Top-down")
    ax3.invert_yaxis()

    # (d) 密度热力
    ax4 = fig.add_subplot(2, 3, 4)
    h, xe, ye = np.histogram2d(ps[:,0], ps[:,1], bins=120,
                                range=[[ps[:,0].min(), ps[:,0].max()],
                                       [ps[:,1].min(), ps[:,1].max()]])
    im4 = ax4.imshow(h.T, origin='lower', aspect='auto', cmap='hot',
                      extent=[xe[0], xe[-1], ye[0], ye[-1]])
    ax4.set_xlabel("X(m)"); ax4.set_ylabel("Y(m)")
    ax4.set_title("Density Heatmap")
    plt.colorbar(im4, ax=ax4, shrink=0.85)

    # (e) XZ 侧视
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.scatter(ps[:,0], ps[:,2], c=cs, s=0.5, alpha=0.5)
    ax5.set_xlabel("X(m)"); ax5.set_ylabel("Z(m)")
    ax5.set_aspect('equal'); ax5.set_title("XZ Side View")
    ax5.invert_yaxis()

    # (f) 径向分布
    ax6 = fig.add_subplot(2, 3, 6)
    center = pts.mean(axis=0)
    dists = np.linalg.norm(pts - center, axis=1)
    ax6.hist(dists, bins=80, color='steelblue', edgecolor='white')
    ax6.axvline(np.mean(dists), color='red', ls='--',
                label=f'mean={np.mean(dists):.2f}m')
    ax6.set_xlabel("Distance from center (m)")
    ax6.set_title("Radial Distribution"); ax6.legend()

    plt.tight_layout()

    if out_img:
        fig.savefig(out_img, dpi=150, bbox_inches='tight')
        print(f"\n  图片已保存: {out_img}")
    else:
        plt.show()
    plt.close()


# ============================================================
# main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="点云质量检查")
    parser.add_argument("ply", help="PLY 文件路径")
    parser.add_argument("--save-img", default=None, help="保存图片 (png)")
    args = parser.parse_args()

    ply_path = Path(args.ply)
    if not ply_path.exists():
        print(f"文件不存在: {ply_path}")
        sys.exit(1)

    print(f"读取: {ply_path} ({ply_path.stat().st_size/1024/1024:.1f} MB)...")
    pts, colors = read_ply(ply_path)

    # 报告
    print(report(pts, colors))

    # 可视化
    try:
        visualize(pts, colors, args.save_img)
    except Exception as e:
        print(f"\n[可视化失败] {e}")


if __name__ == "__main__":
    main()
