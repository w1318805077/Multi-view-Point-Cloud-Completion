# 多视角 RGBD 点云重建系统

> 机械臂手眼系统：拖拽标定 → 绕物闭合扫描 → SAMURAI 分割 → TSDF/Poisson/MLS 表面重建

基于 Dobot 机械臂 + Orbbec RGBD 相机的手眼系统，实现物体自动扫描、SAMURAI 分割与 3D 表面重建。

## 硬件

| 设备 | 型号 |
|------|------|
| 机械臂 | Dobot 系列 (TCP/IP 控制) |
| 深度相机 | Orbbec (1280×720, fx≈654) |
| 安装方式 | 夹爪末端 (眼在手系统) |

## 工作流程

```
采集 → SAMURAI 分割 → TSDF 融合 → Poisson 重建 → MLS 精细重建
```

### 1. 手眼标定

在 `eyeinhand/` 目录下：

```
01_capture_intrinsics.py    → 标定板拍摄
02_calibrate_intrinsics.py  → 相机内参
03_collect_hand_eye_samples.py → 多姿态采样
04_solve_hand_eye.py        → 求解 T_gripper_cam
05_verify_hand_eye.py       → 验证
```

标定结果输出到 `calib_result/`：
- `intrinsics.json` — 相机内参
- `hand_eye_result.json` — 手眼变换矩阵

### 2. 多视角采集

```
python capture_rgbd.py -o captured --name my_object --auto-scan -n 24 --num-anchors 4 --close-loop
```

多锚点拖拽扫描模式：
1. 机械臂进入拖拽模式，用户手动拖至 4 个关键视角（正面/左面/背面/右面）
2. 每段线性插值生成平滑过渡位姿
3. 自动运动到位，逐帧拍摄（支持 burst 去噪、深度质量检测）

| 参数 | 说明 | 默认 |
|------|------|------|
| `-n` | 总帧数 | 12 |
| `--num-anchors` | 锚点数 (关键视角) | 4 |
| `--close-loop` | 闭合扫描 (A3→A0) | 关闭 |
| `--burst` | 每视角连拍去噪帧数 | 3 |
| `--depth-quality` | 最低深度有效比例 | 0.2 |
| `--scan-speed` | 运动速度 (0-100) | 10 |

输出目录结构：
```
captured/my_object/
├── color_000.png / depth_000.png
├── color_001.png / depth_001.png
├── ...
├── intrinsics.json
├── robot_poses.npy          # (N,6) TCP 位姿
└── capture_config.json
```

### 3. 端到端重建

```
python pipeline.py my_object
```

一键执行 7 步管线：

| 步骤 | 脚本 | 功能 |
|------|------|------|
| 1 | `segment_and_clean_depth.py` | SAMURAI 视频分割，去除背景深度 |
| 2 | `reconstruction/debug_single_frame.py` | 单帧点云预览 |
| 3 | `reconstruction/auto_bbox.py` | 自动计算 TSDF 包围盒 |
| 4 | `reconstruction/reconstruct_tsdf.py` + `concat_pointcloud.py` | TSDF 融合 + 多帧拼接 (并行) |
| 5 | `reconstruction/poisson_reconstruct.py` | Poisson 表面重建 |
| 6 | `reconstruction/mls_refine.py` | MLS 上采样 + 精细 Poisson |
| 7 | `reconstruction/compare.py` | 六结果对比可视化 |

### 单独运行重建模块

```bash
# TSDF 重建
python reconstruction/reconstruct_tsdf.py -i captured/my_object_clean \
    --hand-eye calib_result/hand_eye_result.json --voxel 0.001

# 多帧拼接
python reconstruction/concat_pointcloud.py -i captured/my_object_clean \
    --hand-eye calib_result/hand_eye_result.json

# Poisson 重建
python reconstruction/poisson_reconstruct.py -i captured/my_object_clean/concat_pointcloud.ply

# MLS 精细重建
python reconstruction/mls_refine.py -i captured/my_object_clean --hand-eye calib_result/hand_eye_result.json

# 质量检查
python check_pcd.py captured/my_object_clean/complete_pointcloud.ply
```

## 目录结构

```
点云补全/
├── capture_rgbd.py              # 核心采集脚本
├── pipeline.py                  # 端到端重建管线
├── segment_and_clean_depth.py   # SAMURAI 分割 + 深度清理
├── reconstruct_tsdf.py          # TSDF 重建 (Linux 版)
├── check_pcd.py                 # PLY 点云质量检查
├── calib_result/                # 标定结果
├── captured/                    # 采集数据
│   ├── ball/                    # 示例: 球体
│   ├── white_cup/               # 示例: 杯子
│   └── my_object_clean/         # 分割后数据
├── reconstruction/              # 重建子模块
│   ├── reconstruct_tsdf.py
│   ├── concat_pointcloud.py
│   ├── poisson_reconstruct.py
│   ├── mls_refine.py
│   ├── auto_bbox.py
│   ├── debug_single_frame.py
│   └── compare.py
├── eyeinhand/                   # 手眼标定模块
│   ├── hand_eye/                # 变换工具
│   ├── robot/dobot_client.py    # Dobot 驱动
│   └── scripts/                 # 标定流程脚本
├── samurai-master/              # SAMURAI 分割模型
├── dobot-SDK/                   # Dobot SDK
├── scripts/                     # 辅助工具
│   ├── check_pcd.py
│   ├── diagnose_capture.py
│   └── view_debug_frames.py
└── 标定板/                      # 标定板图案生成
```

## 环境依赖

```bash
conda create -n pointcloud python=3.10
conda activate pointcloud
pip install open3d opencv-python numpy scipy torch pyorbbecsdk
```

Dobot SDK: `dobot-SDK/TCP-IP-Python-V4/` 需在 Python path 中。
