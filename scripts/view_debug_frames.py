#!/usr/bin/env python3
"""可视化所有 debug_frame0 变体，用 matplotlib 渲染多视角图片。

用法:
  python view_debug_frames.py              # 渲染所有变体并保存 png
  python view_debug_frames.py --cam-only   # 仅渲染相机坐标系
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import open3d as o3d

# ---- 设置中文字体 ----
_zh_font_paths = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]
_zh_font = None
for _fp in _zh_font_paths:
    if Path(_fp).exists():
        try:
            fm.fontManager.addfont(_fp)
            _prop = fm.FontProperties(fname=_fp)
            plt.rcParams['font.family'] = _prop.get_name()
            _zh_font = _prop
            break
        except Exception:
            pass

if _zh_font is None:
    # 扫描系统字体
    for _fname in fm.findSystemFonts():
        if any(k in _fname.lower() for k in ["noto", "cjk", "wqy", "uming", "ukai"]):
            try:
                fm.fontManager.addfont(_fname)
                _prop = fm.FontProperties(fname=_fname)
                plt.rcParams['font.family'] = _prop.get_name()
                _zh_font = _prop
                break
            except Exception:
                pass
    if _zh_font is None:
        print("[警告] 未找到中文字体，图片标题将使用英文")
# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False

# FILES = [
#     ("相机坐标系 (参考)", "debug_frame0_cam.ply"),
#     ("direct_zyx", "debug_frame0_direct_zyx.ply"),
#     ("direct_xyz", "debug_frame0_direct_xyz.ply"),
#     ("inv_zyx", "debug_frame0_inv_zyx.ply"),
#     ("inv_xyz", "debug_frame0_inv_xyz.ply"),
# ]

FILES = [
    ("相机坐标系 (参考)", "complete_pointcloud.ply"),
    ("direct_zyx", "complete_pointcloud.plyy"),
    ("direct_xyz", "complete_pointcloud.ply"),
    ("inv_zyx", "complete_pointcloud.ply"),
    ("inv_xyz", "complete_pointcloud.ply"),
]



def load_ply(path):
    """用 Open3D 读取 ply 并转为 numpy"""
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else np.zeros((len(pts), 3))
    return pts, colors


def render_four_views(pts, colors, title, out_path):
    """渲染四个视角: 正视/侧视/俯视/3D"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle(title, fontsize=14)

    views = [
        ("正视 (XZ)",  0, 1, "X (m)", "Z (m)"),
        ("侧视 (YZ)",   1, 2, "Y (m)", "Z (m)"),
        ("俯视 (XY)",    0, 2, "X (m)", "Y (m)"),
        ("斜45° 3D", None, None, "", ""),
    ]

    for ax_idx, (vname, ax_x, ax_y, xl, yl) in enumerate(views):
        if ax_idx < 3:
            ax = axes[ax_idx // 2][ax_idx % 2]
            if len(pts) > 50000:
                idx = np.random.choice(len(pts), 50000, replace=False)
                p, c = pts[idx], colors[idx]
            else:
                p, c = pts, colors
            if len(c) > 0:
                ax.scatter(p[:, ax_x], p[:, ax_y], c=c, s=0.5, alpha=0.7, rasterized=True)
            else:
                ax.scatter(p[:, ax_x], p[:, ax_y], s=0.5, c='gray', alpha=0.7, rasterized=True)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.set_title(vname)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
        else:
            if len(pts) > 30000:
                idx = np.random.choice(len(pts), 30000, replace=False)
                p, c = pts[idx], colors[idx]
            else:
                p, c = pts, colors
            from mpl_toolkits.mplot3d import Axes3D  # noqa
            ax = fig.add_subplot(2, 2, 4, projection='3d')
            if len(c) > 0:
                ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=c, s=0.3, alpha=0.7)
            else:
                ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.3, c='gray', alpha=0.7)
            ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
            ax.set_title("斜45° 3D")
            ax.view_init(elev=30, azim=-45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {out_path}")


def render_cam_comparison():
    """并排对比相机坐标系 + 4个 world 变体"""
    cam_path = Path("debug_frame0_cam.ply")
    out_dir = Path("debug_views")
    out_dir.mkdir(exist_ok=True)

    if not cam_path.exists():
        print("debug_frame0_cam.ply 不存在，先运行: python debug_single_frame.py")
        return

    pts_cam, colors_cam = load_ply(cam_path)
    print(f"\n相机坐标系: {len(pts_cam)} 点")
    if len(pts_cam) == 0:
        print("  空点云!")
        return
    print(f"  范围 X: {pts_cam[:,0].min():.3f} ~ {pts_cam[:,0].max():.3f}")
    print(f"  范围 Y: {pts_cam[:,1].min():.3f} ~ {pts_cam[:,1].max():.3f}")
    print(f"  范围 Z: {pts_cam[:,2].min():.3f} ~ {pts_cam[:,2].max():.3f}")

    render_four_views(pts_cam, colors_cam,
                      "相机坐标系 (参考) - 能看到杯子形状吗?",
                      out_dir / "frame0_cam.png")

    labels = ["相机坐标系", "direct_zyx", "direct_xyz", "inv_zyx", "inv_xyz"]
    filenames = [
        "debug_frame0_cam.ply",
        "debug_frame0_direct_zyx.ply",
        "debug_frame0_direct_xyz.ply",
        "debug_frame0_inv_zyx.ply",
        "debug_frame0_inv_xyz.ply",
    ]

    # XY 俯视图并排对比
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    for ax, label, fn in zip(axes, labels, filenames):
        p = Path(fn)
        if not p.exists():
            ax.text(0.5, 0.5, f"不存在\n{fn}", ha='center', va='center',
                    transform=ax.transAxes, fontsize=8)
            ax.set_title(label, fontsize=9)
            continue
        pts, clrs = load_ply(p)
        if len(pts) == 0:
            ax.text(0.5, 0.5, "空", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(label, fontsize=9)
            continue
        if len(pts) > 10000:
            idx = np.random.choice(len(pts), 10000, replace=False)
            ppt, cclr = pts[idx], clrs[idx]
        else:
            ppt, cclr = pts, clrs
        if len(cclr) > 0:
            ax.scatter(ppt[:, 0], ppt[:, 1], c=cclr, s=0.5, alpha=0.7)
        else:
            ax.scatter(ppt[:, 0], ppt[:, 1], s=0.5, c='gray', alpha=0.7)
        ax.set_xlabel("X (m)", fontsize=7)
        ax.set_ylabel("Y (m)", fontsize=7)
        ax.set_title(f"{label}\n{len(pts)} 点", fontsize=9)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=6)
    fig.suptitle("俯视图 (XY) 对比 - 5 个变体", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_xy.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {out_dir / 'comparison_xy.png'}")

    # YZ 侧视图并排对比
    fig2, axes2 = plt.subplots(1, 5, figsize=(25, 5))
    for ax, label, fn in zip(axes2, labels, filenames):
        p = Path(fn)
        if not p.exists():
            ax.text(0.5, 0.5, "不存在", ha='center', va='center',
                    transform=ax.transAxes, fontsize=8)
            ax.set_title(label, fontsize=9)
            continue
        pts, clrs = load_ply(p)
        if len(pts) == 0:
            ax.text(0.5, 0.5, "空", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(label, fontsize=9)
            continue
        if len(pts) > 10000:
            idx = np.random.choice(len(pts), 10000, replace=False)
            ppt, cclr = pts[idx], clrs[idx]
        else:
            ppt, cclr = pts, clrs
        if len(cclr) > 0:
            ax.scatter(ppt[:, 1], ppt[:, 2], c=cclr, s=0.5, alpha=0.7)
        else:
            ax.scatter(ppt[:, 1], ppt[:, 2], s=0.5, c='gray', alpha=0.7)
        ax.set_xlabel("Y (m)", fontsize=7)
        ax.set_ylabel("Z (m)", fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=6)
    fig2.suptitle("侧视图 (YZ) 对比 - 5 个变体", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_yz.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {out_dir / 'comparison_yz.png'}")

    # 统计信息
    print("\n" + "=" * 70)
    print("各变体统计 (世界坐标系)")
    print("=" * 70)
    print(f"{'变体':<20} {'点数':<10} {'X范围':<18} {'Y范围':<18} {'Z范围':<18}")
    print("-" * 70)
    for label, fn in zip(labels, filenames):
        p = Path(fn)
        if not p.exists():
            continue
        pts, _ = load_ply(p)
        if len(pts) == 0:
            continue
        xr = f"{pts[:,0].min():.3f}~{pts[:,0].max():.3f}"
        yr = f"{pts[:,1].min():.3f}~{pts[:,1].max():.3f}"
        zr = f"{pts[:,2].min():.3f}~{pts[:,2].max():.3f}"
        print(f"{label:<20} {len(pts):<10} {xr:<18} {yr:<18} {zr:<18}")

    print("\n图片已保存到 debug_views/ 目录")
    print("请打开 comparison_xy.png 和 comparison_yz.png 对比查看")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam-only", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  单帧点云可视化调试 (matplotlib)")
    print("=" * 60)

    cam_path = Path("debug_frame0_cam.ply")
    if not cam_path.exists():
        print("\n[错误] debug_frame0_cam.ply 不存在!")
        print("  请先运行: python debug_single_frame.py")
        return

    render_cam_comparison()

    print("\n" + "=" * 60)
    print("评判标准")
    print("=" * 60)
    print("""
第1步: 打开 debug_views/frame0_cam.png
  看"正视 (XZ)"和"斜45° 3D"

  [OK]  能看到杯子形状，点集中在 0~0.4m 范围
         → 深度图+内参正确
  [FAIL] 杂乱一团，看不出任何物体轮廓
         → 深度图背景没清干净，或内参不对

第2步: 打开 debug_views/comparison_xy.png 和 comparison_yz.png
  5 个变体并排对比

  找最佳变体的条件 (同时满足):
  [OK] 杯子中心在 Z≈0 附近 (有桌面/底座平面)
  [OK] 杯子直立 (侧视图 YZ 中 Z 轴朝上)
  [OK] 颜色分布自然，没有奇怪的拉伸或扭曲
  [OK] XY 俯视图中能看到杯子的圆形轮廓

第3步: 告诉我哪个变体最好，例如:
  "direct_zyx 最好"
  我会把 reconstruct_tsdf.py 的位姿计算改为对应方式

变体含义:
  direct = T_b2e @ T_gripper_cam (手眼矩阵直接乘)
  inv    = T_b2e @ inv(T_gripper_cam) (手眼矩阵求逆再乘)
  zyx    = 旋转顺序 zyx (Dobot RPY 格式)
  xyz    = 旋转顺序 xyz (固连角格式)
""")

    print(f"\n所有图片在: {Path.cwd() / 'debug_views' / ''}")


if __name__ == "__main__":
    main()
