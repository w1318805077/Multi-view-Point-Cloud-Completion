"""快速诊断拍摄质量 — 检查每帧有效深度、视野覆盖"""
import json, sys
from pathlib import Path
import cv2, numpy as np

data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("captured/my_scan")

# ── 加载 ──
intr = json.load(open(data_dir / "intrinsics.json"))
poses = np.load(data_dir / "robot_poses.npy")

print(f"内参: {intr['width']}x{intr['height']} fx={intr['fx']:.1f}")
print(f"位姿数: {len(poses)}")
print()

# ── 轨迹 ──
x = poses[:, 0] / 1000.0  # m
y = poses[:, 1] / 1000.0
z = poses[:, 2] / 1000.0
print(f"TCP 轨迹:")
print(f"  X: {x.min():.3f} ~ {x.max():.3f} m  (span={np.ptp(x):.3f}m)")
print(f"  Y: {y.min():.3f} ~ {y.max():.3f} m  (span={np.ptp(y):.3f}m)")
print(f"  Z: {z.min():.3f} ~ {z.max():.3f} m  (span={np.ptp(z):.3f}m)")
print()

# ── 逐帧深度质量 ──
print(f"{'帧':>4s}  {'颜色':>6s}  {'有效深度%':>10s}  {'深度均值mm':>11s}  {'评分':>6s}")
print("─" * 50)

for i in range(len(poses)):
    c = cv2.imread(str(data_dir / f"color_{i:03d}.png"))
    d = cv2.imread(str(data_dir / f"depth_{i:03d}.png"), cv2.IMREAD_UNCHANGED)

    c_ok = c is not None
    d_ok = d is not None

    if not d_ok:
        print(f" {i:4d}  {'OK' if c_ok else 'MISS':>6s}  {'N/A':>10s}  {'N/A':>11s}  {'FAIL':>6s}")
        continue

    d_m = d.astype(np.float32) / 1000.0
    valid = (d_m > 0.1) & (d_m < 2.5) & np.isfinite(d_m)
    pct = valid.mean() * 100
    mean_mm = d_m[valid].mean() * 1000 if valid.sum() > 0 else 0

    # 评分
    if pct > 30 and 200 < mean_mm < 1500:
        grade = "★★★"
    elif pct > 15:
        grade = "★★"
    else:
        grade = "★"

    print(f" {i:4d}  {'OK' if c_ok else 'MISS':>6s}  {pct:9.1f}%  {mean_mm:10.0f}mm  {grade:>6s}")

print()
print("  评分: ★★★=可用  ★★=勉强  ★=无效")
print("  有效深度: >30% 且深度在 0.2~1.5m 内较好")
print("  深度均值: 应在 0.2~1.5m 范围内（物体可见距离）")
