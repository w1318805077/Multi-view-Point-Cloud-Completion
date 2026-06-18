#!/usr/bin/env python3
"""六路点云对比: 单帧 vs 多帧拼接 vs TSDF vs Poisson(concat) vs MLS vs Poisson(MLS)。

用法:
  python reconstruction/compare.py ball          # 对比 captured/ball_clean
  python reconstruction/compare.py white_cup     # 对比 captured/white_cup_clean
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import open3d as o3d

SCRIPT_DIR = Path(__file__).resolve().parent.parent

# ---- 中文字体 ----
_zh_font_paths = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
]
for _fp in _zh_font_paths:
    if Path(_fp).exists():
        try:
            fm.fontManager.addfont(_fp)
            _prop = fm.FontProperties(fname=_fp)
            plt.rcParams['font.family'] = _prop.get_name()
            break
        except Exception:
            pass
plt.rcParams['axes.unicode_minus'] = False


def load_ply(path):
    if not Path(path).exists():
        return None, None
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else np.zeros((len(pts), 3))
    return pts, colors


def subsample(pts, colors, max_n=15000):
    if pts is None or colors is None:
        return None, None
    if len(pts) > max_n:
        idx = np.random.choice(len(pts), max_n, replace=False)
        return pts[idx], colors[idx]
    return pts, colors


def add_3d_view(fig, n_rows, n_cols, subplot_pos, pts, colors, title, x_range, y_range, z_range):
    ax = fig.add_subplot(n_rows, n_cols, subplot_pos, projection='3d')
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, s=0.3, alpha=0.7)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(title, fontsize=8)
    ax.set_xlim(x_range); ax.set_ylim(y_range); ax.set_zlim(z_range)
    ax.view_init(elev=25, azim=-45)


def main():
    if len(sys.argv) < 2:
        print("用法: python compare_single_vs_tsdf.py <物体名>")
        print("示例: python compare_single_vs_tsdf.py ball")
        sys.exit(1)

    obj_name = sys.argv[1]
    d = f"captured/{obj_name}_clean"

    # 六路文件路径
    paths = [
        ("单帧",            f"output/single_frame/debug_frame0_{obj_name}.ply"),
        ("多帧拼接",         f"{d}/concat_pointcloud.ply"),
        ("TSDF 融合",        f"{d}/complete_pointcloud.ply"),
        ("Poisson(concat)",  f"{d}/poisson_pointcloud_{obj_name}.ply"),
        ("MLS 上采样",       f"{d}/mls_pointcloud_{obj_name}.ply"),
        ("Poisson(MLS)",     f"{d}/mls_poisson_pointcloud_{obj_name}.ply"),
    ]

    out_dir = Path("output/debug_views")
    out_dir.mkdir(exist_ok=True)

    # ---- 加载 ----
    datasets = []
    for label, path in paths:
        pts, col = load_ply(path)
        n = len(pts) if pts is not None else 0
        status = f"{n} 点" if pts is not None else "不存在"
        print(f"  {label}: {status} ({path})")
        datasets.append((label, pts, col))

    if datasets[0][1] is None:
        print(f"[错误] 单帧 ply 不存在: {paths[0][1]}")
        sys.exit(1)

    # ---- 统一坐标范围 ----
    all_pts = [d[1] for d in datasets if d[1] is not None]
    merged = np.concatenate(all_pts, axis=0)
    x_range = [merged[:, 0].min(), merged[:, 0].max()]
    y_range = [merged[:, 1].min(), merged[:, 1].max()]
    z_range = [merged[:, 2].min(), merged[:, 2].max()]

    # 降采样 + 构造显示数据
    disp = []
    for label, pts, col in datasets:
        if pts is None:
            disp.append((label, None, None, 0))
        else:
            sp, sc = subsample(pts, col)
            disp.append((label, sp, sc, len(pts)))

    n_cols = 6  # 单帧 / 拼接 / TSDF / Poisson(concat) / MLS / Poisson(MLS)
    n_rows = 4  # XY, YZ, XZ, 3D

    views_2d = [
        ("XY 俯视图", 0, 1, "X (m)", "Y (m)", x_range, y_range),
        ("YZ 侧视图", 1, 2, "Y (m)", "Z (m)", y_range, z_range),
        ("XZ 正视图", 0, 2, "X (m)", "Z (m)", x_range, z_range),
    ]

    fig = plt.figure(figsize=(4 * n_cols, 4 * n_rows))
    fig.suptitle(f"点云对比 — {obj_name}  (统一坐标范围)", fontsize=13, fontweight='bold')

    for row_i, (vtitle, ax_x, ax_y, xl, yl, x_lim, y_lim) in enumerate(views_2d):
        for col_j, (dname, dpts, dcol, n_pts) in enumerate(disp):
            ax = fig.add_subplot(n_rows, n_cols, row_i * n_cols + col_j + 1)
            if dpts is None:
                ax.text(0.5, 0.5, "无数据", ha='center', va='center',
                        transform=ax.transAxes, fontsize=12, color='gray')
                ax.set_title(f"{dname}", fontsize=8)
                continue
            ax.scatter(dpts[:, ax_x], dpts[:, ax_y], c=dcol,
                       s=0.5, alpha=0.75, rasterized=True)
            ax.set_xlabel(xl, fontsize=7)
            ax.set_ylabel(yl, fontsize=7)
            ax.set_title(f"{dname} ({vtitle})\n{n_pts} 点", fontsize=8)
            ax.set_xlim(x_lim); ax.set_ylim(y_lim)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

    # 3D 视图行
    row_offset = 3 * n_cols
    for col_j, (dname, dpts, dcol, n_pts) in enumerate(disp):
        subplot_pos = row_offset + col_j + 1
        if dpts is None:
            ax = fig.add_subplot(n_rows, n_cols, subplot_pos)
            ax.text(0.5, 0.5, "无数据", ha='center', va='center',
                    transform=ax.transAxes, fontsize=12, color='gray')
            ax.set_title(f"{dname}", fontsize=8)
        else:
            add_3d_view(fig, n_rows, n_cols, subplot_pos,
                        dpts, dcol, f"{dname} 3D\n{n_pts} 点",
                        x_range, y_range, z_range)

    plt.tight_layout()
    out_path = out_dir / f"compare_{obj_name}.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  已保存: {out_path}")


if __name__ == "__main__":
    main()
