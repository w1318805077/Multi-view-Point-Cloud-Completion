#!/usr/bin/env python3
"""端到端点云重建管线（全方法对比版）。

流程:
  1. SAMURAI 分割 (交互式选框)
  2. 生成单帧点云
  3. 自动检测 TSDF 包围盒
  4. 多帧拼接 + TSDF 融合 (并行)
  5. Poisson 表面重建 (concat 输入, k-NN 法向)
  6. MLS 上采样 + Poisson 表面重建 (深度法向)
  7. 生成六合一对比可视化

用法:
  python pipeline.py ball       # 处理 captured/ball
  python pipeline.py white_cup  # 处理 captured/white_cup
"""

import re
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RECON_DIR = SCRIPT_DIR / "reconstruction"


def run(cmd, desc="", check=True, capture=False):
    """运行 shell 命令并实时打印输出。capture=True 时捕获 stdout 返回。"""
    print(f"\n{'─' * 55}")
    print(f"  [{desc}]")
    print(f"  $ {cmd}")
    print(f"{'─' * 55}")
    if capture:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="")
    else:
        result = subprocess.run(cmd, shell=True, text=True)
    if check and result.returncode != 0:
        print(f"[错误] 步骤失败: {desc}")
        sys.exit(1)
    return result


def parse_bbox(bbox_output):
    """从 auto_bbox.py 输出中提取 --bbox x y z x y z"""
    match = re.search(r"--bbox\s+([\d.\-e]+\s+[\d.\-e]+\s+[\d.\-e]+\s+[\d.\-e]+\s+[\d.\-e]+\s+[\d.\-e]+)", bbox_output)
    if match:
        return match.group(1)
    return None


def main():
    if len(sys.argv) < 2:
        print("用法: python pipeline.py <物体类别名>")
        print("示例: python pipeline.py ball")
        sys.exit(1)

    obj_name = sys.argv[1]
    input_dir = f"captured/{obj_name}"
    output_dir = f"captured/{obj_name}_clean"
    hand_eye = "calib_result/hand_eye_result.json"

    if not Path(input_dir).exists():
        print(f"[错误] 输入目录不存在: {input_dir}")
        sys.exit(1)

    # ============================================================
    # 步骤 1: SAMURAI 分割 (交互式)
    # ============================================================
    run(
        f"rm -rf {output_dir} && "
        f"python segment_and_clean_depth.py "
        f"-i {input_dir} -o {output_dir} "
        f"--device cpu --interactive",
        desc="1/7 SAMURAI 分割 (请在弹出窗口中框选目标物体)"
    )

    # ============================================================
    # 步骤 2: 生成单帧点云
    # ============================================================
    run(
        f"python {RECON_DIR / 'debug_single_frame.py'} "
        f"--input {output_dir} --obj-name {obj_name}",
        desc="2/7 生成单帧点云"
    )

    # ============================================================
    # 步骤 3: 自动检测包围盒 (供 TSDF 使用)
    # ============================================================
    r = run(
        f"python {RECON_DIR / 'auto_bbox.py'} "
        f"-i {output_dir} --hand-eye {hand_eye} --max-depth 1.0",
        desc="3/7 自动计算 TSDF 包围盒",
        check=False,
        capture=True,
    )
    bbox_str = parse_bbox(r.stdout + (r.stderr or ""))
    if bbox_str is None:
        print("[警告] 未能自动解析 bbox，将使用默认 bbox")
        bbox_str = "-0.5 -0.5 -0.2 0.5 0.5 0.3"
    print(f"\n  → bbox: {bbox_str}")

    # ============================================================
    # 步骤 4: 多帧拼接 + TSDF 融合 (并行)
    # ============================================================
    tsdf_cmd = (
        f"python {RECON_DIR / 'reconstruct_tsdf.py'} -i {output_dir} "
        f"--hand-eye {hand_eye} --no-viz --max-depth 1.0 "
        f"--bbox {bbox_str} "
        f"--voxel 0.001 --sdf-trunc 0.005 --no-filter --depth-min 0.02"
    )
    concat_cmd = (
        f"python {RECON_DIR / 'concat_pointcloud.py'} -i {output_dir} --hand-eye {hand_eye}"
    )
    run(f"rm -f {output_dir}/complete_pointcloud.ply {output_dir}/concat_pointcloud.ply",
        desc="清理旧结果", check=False)
    run(f"{tsdf_cmd} & {concat_cmd} & wait",
        desc="4/7 TSDF + 多帧拼接 (并行)")

    # ============================================================
    # 步骤 5: Poisson (concat 输入, k-NN 法向)
    # ============================================================
    run(
        f"python {RECON_DIR / 'poisson_reconstruct.py'} "
        f"-i {output_dir}/concat_pointcloud.ply "
        f"--obj-name {obj_name}",
        desc="5/7 Poisson 表面重建 (concat + k-NN 法向)"
    )

    # ============================================================
    # 步骤 6: MLS 上采样 + Poisson (深度法向)
    # ============================================================
    run(
        f"python {RECON_DIR / 'mls_refine.py'} "
        f"-i {output_dir} --obj-name {obj_name} --hand-eye {hand_eye}",
        desc="6/7 MLS 上采样 + Poisson (深度法向)"
    )

    # ============================================================
    # 步骤 7: 六合一对比可视化
    # ============================================================
    run(
        f"python {RECON_DIR / 'compare.py'} {obj_name}",
        desc="7/7 生成对比图"
    )

    print(f"\n{'═' * 55}")
    print(f"  管线完成!")
    print(f"  可视化: output/debug_views/compare_{obj_name}.png")
    print(f"  单帧点云: output/single_frame/debug_frame0_{obj_name}.ply")
    print(f"  输出目录: {output_dir}/")
    print(f"{'═' * 55}")


if __name__ == "__main__":
    main()
