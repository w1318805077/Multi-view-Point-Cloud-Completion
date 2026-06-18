#!/usr/bin/env python3
"""
SAMURAI 背景分割 + 深度清理脚本
================================
首帧用 box prompt, SAMURAI 自动在后续帧跟踪分割前景物体。
将对应深度图背景区域置为 0, 输出清理后的 RGBD 数据供 TSDF 重建使用。

用法:
  python segment_and_clean_depth.py -i captured/my_object -o captured/my_object_clean
  python segment_and_clean_depth.py -i captured/my_object -o captured/my_object_clean --interactive  # 首帧交互选框
  python segment_and_clean_depth.py -i captured/my_object -o captured/my_object_clean --box 200,100,1000,600
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_SAM2_ROOT = _SCRIPT_DIR / "samurai-master" / "sam2"
if str(_SAM2_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAM2_ROOT))
_DEPS_DIR = _SAM2_ROOT / "sam2" / "deps"
if _DEPS_DIR.exists() and str(_DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPS_DIR))


# ============================================================
# SAMAURAI 视频预测器
# ============================================================

def build_samurai_video_predictor(checkpoint_path, device="cuda"):
    """构建 SAMURAI 视频预测器"""
    from sam2.build_sam import build_sam2_video_predictor

    if "large" in str(checkpoint_path):
        cfg = "configs/samurai/sam2.1_hiera_l.yaml"
    elif "base_plus" in str(checkpoint_path):
        cfg = "configs/samurai/sam2.1_hiera_b+.yaml"
    elif "small" in str(checkpoint_path):
        cfg = "configs/samurai/sam2.1_hiera_s.yaml"
    else:
        cfg = "configs/samurai/sam2.1_hiera_t.yaml"

    predictor = build_sam2_video_predictor(cfg, str(checkpoint_path), device=device)
    return predictor


# ============================================================
# 深度图与可视化
# ============================================================

def fill_mask_holes(mask, close_px=10):
    """填充 mask 内部空洞: 闭运算(膨胀→腐蚀)填洞，保持外边界不扩张。
    解决 SAMURAI 把杯子内部误判为背景的问题。
    返回填充后的 mask。
    """
    mask_u8 = mask.copy().astype(np.uint8)
    if close_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px * 2 + 1, close_px * 2 + 1))
        # 闭运算 = 膨胀(填小洞) → 腐蚀(恢复边界)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    # 找外轮廓并填充内部 (防止闭运算未完全填满的大洞)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_filled = np.zeros_like(mask_u8)
    for cnt in contours:
        cv2.drawContours(mask_filled, [cnt], -1, 1, -1)
    return mask_filled


def apply_mask_to_depth(depth_path, mask_filled):
    """将已填充的 mask 应用到深度图。
    mask_filled: 已经过膨胀+填洞处理的 mask
    轮廓内: 保留原始深度
    轮廓外: 深度置 0 (硬边界)
    """
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        return None
    if mask_filled.shape[:2] != depth_raw.shape[:2]:
        mask_filled = cv2.resize(mask_filled, (depth_raw.shape[1], depth_raw.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
    depth_raw[mask_filled == 0] = 0
    return depth_raw


def inpaint_depth_holes(depth_mm, mask, max_hole_radius=20):
    """修复 mask 区域内深度图中的空洞 (传感器未读到的像素)。
    使用 OpenCV 的 Telea 修复算法，仅对 mask 内的 0 值进行。
    max_hole_radius: 最大修复半径 (像素)
    """
    # 在 mask 内的 0 值像素 = 需要修复
    holes = (depth_mm == 0) & (mask > 0)
    if holes.sum() == 0:
        return depth_mm
    hole_mask = holes.astype(np.uint8)
    inpainted = cv2.inpaint(depth_mm.astype(np.float32), hole_mask,
                             inpaintRadius=max_hole_radius, flags=cv2.INPAINT_TELEA)
    # 只替换 mask 内的空洞，mask 外保持原样
    result = depth_mm.copy()
    result[holes] = inpainted[holes]
    return result


def save_visualization(color_bgr, mask, depth_clean, vis_dir, stem):
    """保存 RGB mask 叠加和深度图可视化"""
    # 调整 mask 到颜色图大小
    if mask.shape[:2] != color_bgr.shape[:2]:
        mask = cv2.resize(mask, (color_bgr.shape[1], color_bgr.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
        mask = mask.astype(np.uint8)

    # RGB 叠加: 前景=原色, 背景=暗蓝, 轮廓=绿
    overlay = color_bgr.copy()
    bg_area = (mask == 0)
    overlay[bg_area] = (overlay[bg_area] * 0.3 +
                         np.array([100, 0, 0], dtype=np.uint8) * 0.7).astype(np.uint8)
    contour = cv2.Canny((mask * 255).astype(np.uint8), 50, 150)
    overlay[contour > 0] = [0, 255, 0]
    cv2.imwrite(str(vis_dir / f"{stem}_masked.png"), overlay)

    # 深度可视化: 用 log 映射让过渡区可见, 背景=深灰
    if depth_clean is not None:
        depth_vis = depth_clean.copy().astype(np.float32)
        valid = depth_vis > 0
        if valid.sum() > 0:
            # log 映射: 将宽范围压缩到 0-1, 过渡区更可见
            d_log = np.log1p(depth_vis)
            lo, hi = np.percentile(d_log[valid], [2, 98])
            depth_vis = np.clip((d_log - lo) / max(hi - lo, 0.01), 0, 1)
            depth_vis = (depth_vis * 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            depth_color[~valid] = [40, 40, 40]
        else:
            depth_color = np.zeros(depth_clean.shape[:2] + (3,), dtype=np.uint8)
        cv2.imwrite(str(vis_dir / f"{stem}_depth.png"), depth_color)


# ============================================================
# 主流程: SAMURAI 视频分割
# ============================================================

def process_frames_samurai(predictor, color_files, depth_files, output_dir, args, box):
    """
    用 SAMURAI 视频预测器: 首帧 box → 自动跟踪所有帧
    """
    # 创建临时帧目录 (SAMURAI 需要目录作为输入)
    tmp_dir = output_dir / "_samurai_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 复制/链接颜色图到临时目录 (SAMURAI 按文件名排序读取)
    name_map = []  # (tmp_name, original_color_path, original_depth_path)
    for idx, (c_path, d_path) in enumerate(zip(color_files, depth_files)):
        tmp_name = f"{idx:08d}.jpg"
        tmp_dst = tmp_dir / tmp_name
        if not tmp_dst.exists():
            img = cv2.imread(str(c_path))
            cv2.imwrite(str(tmp_dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        name_map.append((tmp_name, c_path, d_path))

    vis_dir = output_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        state = predictor.init_state(str(tmp_dir))

        # 首帧 box (x1, y1, x2, y2)
        bbox = np.array(box)
        _, _, masks = predictor.add_new_points_or_box(
            state, box=bbox, frame_idx=0, obj_id=0
        )

        # 跟踪所有帧
        all_masks = {}  # frame_idx -> mask
        for frame_idx, object_ids, masks_out in predictor.propagate_in_video(state):
            if len(masks_out) > 0:
                mask = masks_out[0][0].cpu().numpy()
                mask_bool = mask > 0.0
                all_masks[frame_idx] = mask_bool.astype(np.uint8)

        state = None  # 释放

    # 应用到每帧
    for idx, (tmp_name, c_path, d_path) in enumerate(name_map):
        color_bgr = cv2.imread(str(c_path))
        if color_bgr is None:
            continue

        mask = all_masks.get(idx)
        if mask is None:
            print(f"  [{idx+1}/{len(color_files)}] {c_path.name} 无 mask (跳过)")
            continue

        # 填充 mask 内部空洞 (杯子内部被误判为背景)
        mask_filled = fill_mask_holes(mask, close_px=args.dilate)
        fg_pct = mask.mean() * 100
        fg_filled_pct = mask_filled.mean() * 100

        if args.dry_run:
            # 生成可视化 (同时显示原始和填充后的 mask)
            if mask.shape[:2] != color_bgr.shape[:2]:
                mask = cv2.resize(mask, (color_bgr.shape[1], color_bgr.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
                mask_filled = cv2.resize(mask_filled, (color_bgr.shape[1], color_bgr.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
            # 原始 mask 可视化: 绿色=原始前景
            overlay = color_bgr.copy()
            overlay[mask > 0] = (overlay[mask > 0] // 2 +
                                  np.array([0, 128, 0], dtype=np.uint8) // 2)
            # 填充 mask 叠加蓝色边框 (已填充区域)
            filled_only = (mask_filled > 0) & (mask == 0)
            overlay[filled_only] = (overlay[filled_only] * 0.5 +
                                     np.array([200, 100, 0], dtype=np.uint8) * 0.5).astype(np.uint8)
            cv2.imwrite(str(vis_dir / f"mask_vis_{Path(c_path).stem}.png"), overlay)
            print(f"  [{idx+1}/{len(color_files)}] 原始={fg_pct:.1f}% → 填充后={fg_filled_pct:.1f}%")
            continue

        # 清理深度图 (使用填充后的 mask, 硬边界)
        depth_clean = apply_mask_to_depth(d_path, mask_filled)
        if depth_clean is None:
            print(f"  [{idx+1}/{len(color_files)}] {c_path.name} 跳过 (无法读取深度)")
            continue

        # 修复 mask 内的深度空洞 (传感器盲区)
        if args.inpaint > 0:
            n_holes = ((depth_clean == 0) & (mask_filled > 0)).sum()
            if n_holes > 0:
                depth_clean = inpaint_depth_holes(depth_clean, mask_filled,
                                                   max_hole_radius=args.inpaint)
                print(f"    深度修复: {n_holes}px 空洞")

        # 保存 (原始格式供 TSDF)
        cv2.imwrite(str(output_dir / c_path.name), color_bgr)
        cv2.imwrite(str(output_dir / d_path.name), depth_clean)

        # 可视化 (使用填充后的 mask)
        stem = Path(c_path).stem
        save_visualization(color_bgr, mask_filled, depth_clean, vis_dir, stem)

        print(f"  [{idx+1}/{len(color_files)}] {c_path.name} 原始={fg_pct:.1f}% → 填充后={fg_filled_pct:.1f}%")

    # 清理临时目录
    shutil.rmtree(tmp_dir, ignore_errors=True)


def get_box_interactive(color_files):
    """交互式选择首帧 box"""
    img = cv2.imread(str(color_files[0]))
    print("\n  请在弹出窗口中用鼠标拖选物体框, 按 ENTER 确认, 按 C 取消")
    print("  (若无 GUI, 使用 --box x1,y1,x2,y2 指定)")
    r = cv2.selectROI("Select Object (ENTER=confirm, C=cancel)", img, False)
    cv2.destroyAllWindows()
    x, y, w, h = r
    if w == 0 or h == 0:
        print("  [警告] 未选择有效区域, 使用默认中心框")
        return None
    box = [x, y, x + w, y + h]
    print(f"  选择 box: {box}")
    return box


# ============================================================
# main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SAMURAI 背景分割 + 深度清理")
    parser.add_argument("-i", "--input", required=True, help="输入目录")
    parser.add_argument("-o", "--output", required=True, help="输出目录")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint 路径, 默认 samurai-master/sam2/checkpoints/sam2.1_hiera_tiny.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="device")
    parser.add_argument("--box", type=str, default=None,
                        help="首帧 box: x1,y1,x2,y2 (逗号分隔)")
    parser.add_argument("--interactive", action="store_true",
                        help="首帧交互选框 (弹出 OpenCV 窗口)")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅生成 mask 可视化, 不清理深度图")
    parser.add_argument("--dilate", type=int, default=15,
                        help="mask 闭运算核大小, 填内部空洞 (像素, 默认 15, 不扩张外边界)")
    parser.add_argument("--inpaint", type=int, default=0,
                        help="修复 mask 内深度空洞的最大半径 (像素, 0=关闭, 默认 0)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.is_dir():
        print(f"[错误] 输入目录不存在: {input_dir}")
        sys.exit(1)

    # checkpoint
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = _SCRIPT_DIR / "samurai-master/sam2/checkpoints/sam2.1_hiera_tiny.pt"
    if not ckpt_path.exists():
        print(f"[错误] checkpoint 不存在: {ckpt_path}")
        sys.exit(1)

    # 文件列表
    color_files = sorted(input_dir.glob("color_*.png"))
    depth_files = sorted(input_dir.glob("depth_*.png"))
    if not color_files:
        print(f"[错误] 未找到 color_*.png: {input_dir}")
        sys.exit(1)

    print("=" * 60)
    print("  SAMURAI 背景分割 + 深度清理")
    print("=" * 60)
    print(f"  输入: {input_dir}")
    print(f"  输出: {output_dir}")
    print(f"  帧数: {len(color_files)}")
    print(f"  Device: {args.device}")
    print()

    # 首帧 box
    if args.box:
        box = [int(v) for v in args.box.split(",")]
        print(f"[0/3] 首帧 box: {box}")
    elif args.interactive:
        box = get_box_interactive(color_files)
        if box is None:
            sys.exit(1)
    else:
        # 默认中心 box, 85%
        img = cv2.imread(str(color_files[0]))
        h, w = img.shape[:2]
        box = [int(w * 0.075), int(h * 0.075), int(w * 0.925), int(h * 0.925)]
        print(f"[0/3] 首帧 box (自动): {box}")

    # 构建 SAMURAI 模型
    print("\n[1/3] 加载 SAMURAI 模型...")
    predictor = build_samurai_video_predictor(ckpt_path, device=args.device)
    print("  模型加载完成")

    output_dir.mkdir(parents=True, exist_ok=True)

    # SAMURAI 分割
    process_frames_samurai(predictor, color_files, depth_files, output_dir, args, box)

    # 复制元数据
    print(f"\n[3/3] 复制元数据...")
    for f in ["intrinsics.json", "robot_poses.npy", "poses.npy", "capture_config.json"]:
        src = input_dir / f
        if src.exists():
            shutil.copy2(str(src), str(output_dir / f))
            print(f"  复制: {f}")
        else:
            print(f"  跳过: {f}")

    print(f"\n[完成] 输出到: {output_dir}")
    if not args.dry_run:
        print(f"  TSDF 重建:")
        print(f"  python reconstruct_tsdf.py -i {output_dir} "
              f"--hand-eye calib_result/hand_eye_result.json --no-viz --postprocess --crop-radius 0.5")


if __name__ == "__main__":
    main()
