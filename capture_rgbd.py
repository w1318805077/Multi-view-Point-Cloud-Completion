#!/usr/bin/env python3
"""
多视角 RGBD 采集脚本 — 自动读取 Dobot 机械臂位姿
==================================================
相机固定在机械臂末端夹爪上方，移动机械臂到多个视角拍摄 RGBD。

输出目录结构:
  <output>/<name>/
  ├── color_000.png
  ├── depth_000.png
  ├── color_001.png
  ├── depth_001.png
  ├── ...
  ├── intrinsics.json           # 相机内参
  ├── robot_poses.npy           # (N, 6) 末端位姿 [x,y,z,rx,ry,rz] mm/deg
  └── capture_config.json       # 拍摄参数

位姿链路:
  T_base_to_cam = T_base_to_ee @ T_gripper_cam
  其中 T_gripper_cam 来自手眼标定结果 (hand_eye_result.json)

用法:
  python capture_rgbd.py -o captured -n my_object             # 交互模式
  python capture_rgbd.py -o captured -n my_object --robot-ip 192.168.5.1
  python capture_rgbd.py --mode turntable -n 12 -s 30         # 转台回退

依赖 (anygrasp 环境):
  pip install pyorbbecsdk
"""

import json
import msvcrt
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------- Dobot SDK 路径 ----------
_DOBOT_SDK = Path(__file__).resolve().parent / "dobot-SDK" / "TCP-IP-Python-V4"
if _DOBOT_SDK.exists():
    sys.path.insert(0, str(_DOBOT_SDK))
    from dobot_api import DobotApiDashboard
else:
    DobotApiDashboard = None


class DobotClient:
    def __init__(self, ip="192.168.1.100", port=29999):
        if DobotApiDashboard is None:
            raise RuntimeError(
                f"Dobot SDK 未找到。请确认 {_DOBOT_SDK} 目录存在。"
            )
        self.ip = ip
        self.port = port
        self._dash = None

    def connect(self):
        self._dash = DobotApiDashboard(self.ip, self.port)
        print(f"[Dobot] 已连接 {self.ip}:{self.port}")

        # 1. 清除报警
        cr = str(self._dash.ClearError())
        print(f"  ClearError: {cr.strip()}")

        # 2. 上电
        pwr = str(self._dash.PowerOn())
        print(f"  PowerOn:    {pwr.strip()}")
        time.sleep(2.0)

        # 3. 使能
        er = str(self._dash.EnableRobot())
        print(f"  EnableRobot:{er.strip()}")
        time.sleep(2.0)

        # 4. 检查错误
        if "Control Mode Is Not Tcp" in er or "Control Mode Is Not Tcp" in pwr:
            print(f"\n  [错误] 机械臂未处于 TCP 远程控制模式！")
            print(f"  → DobotStudio → 连接 → TCP/IP 模式")
            print(f"  → 或按机械臂本体 Enable 按钮")
            raise RuntimeError("机械臂不在 TCP 控制模式")

        # 5. 诊断：查看机器人模式
        rm = str(self._dash.RobotMode())
        print(f"  RobotMode:  {rm.strip()}")
        # RobotMode: 0=未上电, 1=未使能, 2=standby, 3=running, 4=suspended, 5=已使能空闲

        # 6. 设置全局速度
        sf = str(self._dash.SpeedFactor(100))
        print(f"  SpeedFactor:{sf.strip()}")

    def get_pose_mm_deg(self):
        reply = self._dash.GetPose()
        # Dobot API 错误返回如 "-2,{},GetPose();"
        if reply is None or (isinstance(reply, str) and reply.strip().startswith("-")):
            raise RuntimeError(f"Dobot API 错误: {reply}")
        nums = re.findall(r"-?\d+\.?\d*", reply)
        if len(nums) < 6:
            raise RuntimeError(f"无法解析位姿: {reply}")
        return [float(x) for x in nums[-6:]]

    def start_drag(self):
        print(f"[Dobot] 进入拖拽模式: {self._dash.StartDrag()}")

    def stop_drag(self):
        print(f"[Dobot] 退出拖拽模式: {self._dash.StopDrag()}")

    def mov_l(self, pose_mm_deg, speed=30, accel=30):
        """直线运动到目标位姿 [x,y,z,rx,ry,rz] mm/deg"""
        x, y, z, rx, ry, rz = pose_mm_deg
        reply = self._dash.MovL(x, y, z, rx, ry, rz,
                                 coordinateMode=0, v=speed, a=accel)
        reply_str = str(reply).strip()
        first_token = reply_str.split(",")[0].strip()
        if first_token != "0":
            # 解释常见错误码
            code = int(first_token) if first_token.lstrip('-').isdigit() else None
            msgs = {
                -1: "指令执行失败",
                -2: "机械臂未使能(EnableRobot)",
                -3: "参数错误/机械臂未使能/未上电",
                -4: "通信错误",
            }
            hint = msgs.get(code, "")
            raise RuntimeError(f"MovL({x:.1f},{y:.1f},{z:.1f}) 返回{first_token}: {hint} | {reply_str[:80]}")
        time.sleep(0.3)

    def mov_j(self, pose_mm_deg, speed=30, accel=30):
        """关节运动到目标位姿"""
        x, y, z, rx, ry, rz = pose_mm_deg
        reply = self._dash.MovJ(x, y, z, rx, ry, rz,
                                 coordinateMode=0, v=speed, a=accel)
        reply_str = str(reply).strip()
        first_token = reply_str.split(",")[0].strip()
        if first_token != "0":
            raise RuntimeError(f"MovJ 返回{first_token}: {reply_str[:80]}")
        time.sleep(0.3)

    def close(self):
        if self._dash:
            self._dash.close()
            print("[Dobot] 已断开")


try:
    from pyorbbecsdk import Config, OBFormat, OBSensorType, Pipeline
except ImportError:
    Config = None
    Pipeline = None
    OBFormat = None
    OBSensorType = None


class OrbbecCamera:
    def __init__(self, intrinsics_path=None):
        self._pipeline = None
        self.intrinsics = None
        self.width = 0
        self.height = 0
        self._intrinsics_path = intrinsics_path
        self._color_w = 0
        self._color_h = 0

    def start(self):
        if Pipeline is None:
            raise ImportError("pyorbbecsdk 未安装。请在 anygrasp 环境下运行: pip install pyorbbecsdk")
        pipeline = Pipeline()
        config = Config()
        # 深度流: 640x480
        config.enable_video_stream(
            OBSensorType.DEPTH_SENSOR, 640, 480, 30, OBFormat.Y16
        )
        # 彩色流: 默认分辨率（1280x720），深度在 grab_rgbd 中上采样对齐
        profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        color_profile = profile_list.get_default_video_stream_profile()
        config.enable_stream(color_profile)
        pipeline.start(config)
        self._pipeline = pipeline
        self._color_w = color_profile.get_width()
        self._color_h = color_profile.get_height()

        # 直接用标定内参（1280x720），不缩放
        calib_intr = None
        paths_to_try = [self._intrinsics_path] if self._intrinsics_path else []
        if not paths_to_try:
            auto = Path(__file__).parent / "calib_result" / "intrinsics.json"
            if auto.exists():
                paths_to_try = [str(auto)]

        for ip in paths_to_try:
            try:
                with open(ip) as f:
                    c = json.load(f)
                self.width = c["width"]
                self.height = c["height"]
                self.intrinsics = {
                    "width": self.width, "height": self.height,
                    "fx": c["fx"], "fy": c["fy"],
                    "cx": c["cx"], "cy": c["cy"],
                    "dist": c.get("dist", [0, 0, 0, 0, 0]),
                }
                print(f"[相机] 内参 ({self.width}x{self.height}, "
                      f"fx={c['fx']:.1f}, 误差 {c.get('reprojection_error_px', '?'):.2f}px)")
                calib_intr = self.intrinsics
                break
            except Exception:
                continue

        if calib_intr is None:
            self.width = self._color_w
            self.height = self._color_h
            self.intrinsics = {
                "width": self.width, "height": self.height,
                "fx": self.width * 0.8, "fy": self.width * 0.8,
                "cx": self.width / 2.0, "cy": self.height / 2.0,
            }
            print("[相机] 使用默认内参")

        print(f"[相机] color={self._color_w}x{self._color_h}, depth=640x480→{self._color_w}x{self._color_h}")

    def grab_rgbd(self):
        """返回 (bgr_numpy, depth_meters_numpy)，彩色已对齐到深度分辨率"""
        frames = self._pipeline.wait_for_frames(2000)
        if frames is None:
            return None, None
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            return None, None

        # 彩色 (支持 RGB / BGR / MJPG)
        cfmt = color_frame.get_format()
        cdata = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
        cw, ch = color_frame.get_width(), color_frame.get_height()
        if cfmt == OBFormat.RGB:
            color = cv2.cvtColor(cdata.reshape((ch, cw, 3)), cv2.COLOR_RGB2BGR)
        elif cfmt == OBFormat.BGR:
            color = cdata.reshape((ch, cw, 3)).copy()
        elif cfmt == OBFormat.MJPG:
            color = cv2.imdecode(cdata, cv2.IMREAD_COLOR)
        else:
            color = cv2.cvtColor(cdata.reshape((ch, cw, 3)), cv2.COLOR_RGB2BGR)

        # 深度 → 上采样到彩色分辨率
        ddata = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        dw, dh = depth_frame.get_width(), depth_frame.get_height()
        depth_m = ddata.reshape((dh, dw)).astype(np.float32) / 1000.0
        if (cw, ch) != (dw, dh):
            depth_m = cv2.resize(depth_m, (cw, ch), interpolation=cv2.INTER_NEAREST)

        return color, depth_m

    def stop(self):
        if self._pipeline:
            self._pipeline.stop()
            print("[相机] 已关闭")


def _check_depth_quality(depth_m, min_valid_ratio=0.2, min_range=0.2, max_range=2.5):
    """
    检查深度图质量。
    返回: (ok: bool, ratio: float, info: dict)
    """
    valid = (depth_m > min_range) & (depth_m < max_range) & np.isfinite(depth_m)
    ratio = valid.mean()
    info = {
        "ratio": ratio,
        "n_valid": int(valid.sum()),
        "d_min": float(depth_m[valid].min()) if valid.any() else 0,
        "d_max": float(depth_m[valid].max()) if valid.any() else 0,
        "d_mean": float(depth_m[valid].mean()) if valid.any() else 0,
    }
    ok = ratio >= min_valid_ratio
    return ok, ratio, info


def _capture_burst(camera, n_burst=3):
    """
    多帧拍摄去噪: 连续拍 n 帧，取逐像素中值。
    返回 (color, depth_m)
    """
    if n_burst <= 1:
        return camera.grab_rgbd()

    colors = []
    depths = []
    for _ in range(n_burst):
        c, d = camera.grab_rgbd()
        if c is not None and d is not None:
            colors.append(c)
            depths.append(d)
        time.sleep(0.05)

    if not colors:
        return None, None

    # 颜色取中值
    color = np.median(np.stack(colors, axis=0), axis=0).astype(np.uint8)
    # 深度取中值 (在有效深度处)
    depth = np.median(np.stack(depths, axis=0), axis=0).astype(np.float32)
    return color, depth


def _depth_median_filter(depth_m, kernel_size=3):
    """
    深度中值滤波：剔除孤立飞点。
    kernel_size 为 3 时快速去除椒盐噪声，5 去斑点。
    """
    d = depth_m.copy()
    mask = d > 0
    if mask.sum() < 10:
        return d
    # 对整图做中值滤波
    d_filt = cv2.medianBlur(d, kernel_size)
    # 替换飞点 (与邻域中值偏差 > 0.1m)
    diff = np.abs(d - d_filt)
    outliers = mask & (diff > 0.1)
    d[outliers] = d_filt[outliers]
    d[~mask] = 0  # 保持无效区为0
    return d



def _interpolate_poses(anchors, num_per_segment, close_loop=False):
    """
    锚点位姿之间线性插值 (RPY 自动取最短路径).

    anchors: list of [x,y,z,rx,ry,rz] mm/deg
    num_per_segment: 每段插值帧数
    close_loop: 是否闭合 (A3→A0 也插值)

    返回: list of [x,y,z,rx,ry,rz]
    """
    if close_loop:
        anchors = anchors + [anchors[0]]  # 闭合: A0→A1→A2→A3→A0

    poses = []
    for a in range(len(anchors) - 1):
        src = anchors[a]
        dst = list(anchors[a + 1])
        # 角度解绕: 取最短路径 (避免 -161→180 绕 341°)
        for j in range(3, 6):
            diff = dst[j] - src[j]
            if diff > 180:
                dst[j] -= 360
            elif diff < -180:
                dst[j] += 360

        for f in range(num_per_segment):
            frac = f / num_per_segment
            interp = [src[j] + frac * (dst[j] - src[j]) for j in range(6)]
            # 归一化到 [-180, 180]
            interp[3] = (interp[3] + 180) % 360 - 180
            interp[4] = (interp[4] + 180) % 360 - 180
            interp[5] = (interp[5] + 180) % 360 - 180
            poses.append(interp)
    # 最后一个锚点 (用原始值, 已在有效范围)
    poses.append(list(anchors[-1]))
    return poses


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="多视角 RGBD 采集 (Dobot 机械臂自动读位姿)",
    )
    parser.add_argument("--mode", choices=["robot_arm", "turntable"],
                        default="robot_arm")
    parser.add_argument("-n", "--num-frames", type=int, default=12,
                        help="总拍摄帧数 (自动均分到各段)")
    parser.add_argument("-s", "--step", type=float, default=30.0,
                        help="转台模式角度步进")
    parser.add_argument("-o", "--output", default="captured")
    parser.add_argument("--name", default="scan", help="扫描名称")
    parser.add_argument("--robot-ip", default="192.168.1.100")
    parser.add_argument("--no-robot", action="store_true",
                        help="无机械臂 (转台或手动输入)")
    parser.add_argument("--no-drag", action="store_true",
                        help="不进入拖拽模式")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--intrinsics", default=None,
                        help="相机内参 JSON 文件 (默认自动找 calib_result/intrinsics.json)")
    parser.add_argument("--burst", type=int, default=3,
                        help="每视角连拍帧数 (中值去噪), 默认 3")
    parser.add_argument("--depth-quality", type=float, default=0.2,
                        help="最低深度有效比例 (0-1), 默认 0.2")
    parser.add_argument("--depth-min", type=float, default=0.2,
                        help="最小有效深度 (米), 默认 0.2")
    parser.add_argument("--depth-max", type=float, default=2.5,
                        help="最大有效深度 (米), 默认 2.5")
    parser.add_argument("--auto-scan", action="store_true",
                        help="多锚点拖拽扫描: 拖 N 个关键视角, 自动插值拍摄")
    parser.add_argument("--num-anchors", type=int, default=4,
                        help="锚点数量 (拖拽几个关键位姿), 默认 4")
    parser.add_argument("--close-loop", action="store_true",
                        help="闭合扫描: 最后一段 A_N→A_0 也插值拍摄")
    parser.add_argument("--scan-speed", type=int, default=10,
                        help="机械臂运动速度 (0-100), 默认 10")
    args = parser.parse_args()

    output_dir = Path(args.output) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)

    # 连接相机
    camera = OrbbecCamera(intrinsics_path=args.intrinsics)
    try:
        camera.start()
    except Exception as e:
        print(f"[错误] 相机启动失败: {e}")
        return

    # 保存内参
    intr = camera.intrinsics
    with open(output_dir / "intrinsics.json", "w") as f:
        json.dump(intr, f, indent=2)

    if args.auto_scan:
        _run_auto_scan(camera, output_dir, args)
    elif args.mode == "turntable":
        _run_turntable(camera, output_dir, args)
    else:
        _run_robot_arm(camera, output_dir, args)


def _run_robot_arm(camera, output_dir, args):
    """机械臂模式: 逐帧拍摄，自动读取位姿"""
    robot = None
    if not args.no_robot:
        try:
            robot = DobotClient(args.robot_ip)
            robot.connect()
            if not args.no_drag:
                robot.start_drag()
        except Exception as e:
            print(f"[警告] 机械臂连接失败: {e}")
            print("  将切换到手动输入模式")

    config = {
        "mode": "robot_arm",
        "num_frames": args.num_frames,
        "width": camera.width,
        "height": camera.height,
        "depth_scale": 1000.0,
        "robot_ip": args.robot_ip,
    }

    print(f"\n{'='*50}")
    print(f"  机械臂模式: {args.num_frames} 个视角")
    print(f"  输出: {output_dir}")
    if robot:
        print(f"  机械臂: {args.robot_ip} (位姿自动读取)")
    else:
        print(f"  机械臂: 手动输入位姿")
    print(f"  去噪: burst={args.burst}  深度范围: {args.depth_min:.1f}-{args.depth_max:.1f}m")
    print(f"{'='*50}")
    print("\n  操作:")
    print("    预览窗口中: [Space/Enter] 拍摄  [r] 重拍  [q] 退出")
    print("    深度预览中: 绿色=良好 黄色=太近 红色=无效/太远\n")

    cv2.namedWindow("Capture RGBD", cv2.WINDOW_NORMAL)

    robot_poses = []
    i = 0
    captured_this_frame = False

    while i < args.num_frames:
        # 实时预览
        color_pre, depth_pre = camera.grab_rgbd()
        if color_pre is None:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            continue

        vis = color_pre.copy()
        # 状态栏
        txt = f"[{i+1}/{args.num_frames}] "
        if robot:
            try:
                p = robot.get_pose_mm_deg()
                txt += f"TCP=[{p[0]:.0f},{p[1]:.0f},{p[2]:.0f}]mm"
            except Exception:
                txt += "TCP=?"
        else:
            txt += "手动模式"
        txt += "  [Space]拍摄 [r]重拍 [q]退出"
        cv2.putText(vis, txt, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # ---- 深度质量叠加 (增强预览) ----
        if depth_pre is not None:
            d_vis = depth_pre.copy()
            # 深度分段着色: 0-0.2m (太近) 黄, 0.2-2.5m (良好) 绿, 2.5+ (无效) 红
            d_norm = np.clip(d_vis / args.depth_max, 0, 1)
            d_rgb = np.zeros((*d_vis.shape, 3), dtype=np.uint8)
            # 良好深度 (depth_min ~ depth_max): 绿色
            mask_good = (d_vis >= args.depth_min) & (d_vis <= args.depth_max)
            d_rgb[mask_good, 1] = 255  # 绿色
            # 太近 (< depth_min): 黄色
            mask_near = (d_vis > 0) & (d_vis < args.depth_min)
            d_rgb[mask_near, 0] = 255; d_rgb[mask_near, 1] = 255  # 黄色
            # 太远/无效: 红色(暗)
            mask_far = (d_vis > args.depth_max) | (d_vis <= 0)
            d_rgb[mask_far, 2] = 128  # 暗红

            d_vis_small = cv2.resize(d_rgb, (200, 150), interpolation=cv2.INTER_NEAREST)
            vis[0:150, -200:, :] = d_vis_small

            # 深度质量统计
            ok, ratio, info = _check_depth_quality(
                depth_pre, args.depth_quality, args.depth_min, args.depth_max
            )
            quality_text = (
                f"D:{info['d_min']:.1f}-{info['d_max']:.1f}m"
                f"|{ratio*100:.0f}% "
                + ("OK" if ok else "LOW!")
            )
            qual_color = (0, 255, 0) if ok else (0, 0, 255)
            cv2.putText(vis, quality_text, (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, qual_color, 2)

            # 深度直方图 (右边小窗)
            hist_w = 200
            hist_h = 80
            hist_vis = np.full((hist_h, hist_w, 3), 30, dtype=np.uint8)
            valid_depths = depth_pre[(depth_pre > 0) & (depth_pre < args.depth_max)]
            if len(valid_depths) > 100:
                hist, edges = np.histogram(valid_depths, bins=50,
                                            range=(0, args.depth_max))
                hist_norm = hist / (hist.max() + 1e-8) * (hist_h - 2)
                for b in range(50):
                    if hist[b] > 0:
                        x1 = int(b * hist_w / 50)
                        x2 = int((b + 1) * hist_w / 50) - 1
                        y = hist_h - 1 - int(hist_norm[b])
                        # 绿色 = 良好区域, 黄色 = 边缘
                        bin_center = (edges[b] + edges[b+1]) / 2
                        c = (0, 200, 0) if (args.depth_min <= bin_center <= args.depth_max) else (0, 100, 100)
                        hist_vis[y:hist_h-1, x1:x2] = c
                # 标记 depth_min / depth_max 线
                dm_x = int(args.depth_min / args.depth_max * hist_w)
                cv2.line(hist_vis, (dm_x, 0), (dm_x, hist_h), (0, 255, 255), 1)
            vis[vis.shape[0]-80:vis.shape[0], -200:, :] = hist_vis

        cv2.imshow("Capture RGBD", vis)
        key = cv2.waitKey(30) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            if robot_poses:
                i -= 1
                robot_poses.pop()
                # 删除已保存的文件
                for suffix in [f"color_{i:03d}.png", f"depth_{i:03d}.png"]:
                    fp = output_dir / suffix
                    if fp.exists():
                        fp.unlink()
                print(f"  [重拍] 已回退，删除 frame {i}, 当前第 {i+1} 帧")
            continue
        elif key in (ord(" "), 13):  # Space 或 Enter
            # ---- Burst 拍摄去噪 ----
            color_shoot, depth_shoot = _capture_burst(camera, args.burst)
            if color_shoot is None or depth_shoot is None:
                print("  [警告] 拍摄失败，重试")
                continue

            # ---- 深度质量检查 ----
            ok, ratio, info = _check_depth_quality(
                depth_shoot, args.depth_quality, args.depth_min, args.depth_max
            )
            print(f"\n  [{i+1}/{args.num_frames}] "
                  f"D={info['d_min']:.2f}-{info['d_max']:.2f}m "
                  f"valid={ratio*100:.0f}% "
                  f"({'PASS' if ok else 'LOW'})")
            if not ok:
                print(f"  [警告] 深度质量不足 ({ratio*100:.0f}% < {args.depth_quality*100:.0f}%)")
                print(f"    按 [Space] 强制拍摄  [r] 回退重拍  [其他键] 跳过")
                cv2.putText(vis, "LOW QUALITY! [Space]=force [r]=retry", (10, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.imshow("Capture RGBD", vis)
                key2 = cv2.waitKey(0) & 0xFF
                if key2 == ord("r"):
                    continue  # 回到预览，重试
                elif key2 not in (ord(" "), 13):
                    continue  # 不强制拍摄，跳过

            # ---- 读取位姿 ----
            if robot:
                try:
                    pose = robot.get_pose_mm_deg()
                except Exception:
                    print("  [警告] 位姿读取失败"); continue
                print(f"    TCP=[{pose[0]:.1f},{pose[1]:.1f},{pose[2]:.1f}]mm")
            else:
                pose = [0, 0, 0, 0, 0, 0]

            # ---- 深度预处理 (中值滤波去飞点) ----
            depth_clean = _depth_median_filter(depth_shoot)

            # ---- 保存 ----
            cv2.imwrite(str(output_dir / f"color_{i:03d}.png"), color_shoot)
            depth_mm = (depth_clean * 1000.0).astype(np.uint16)
            cv2.imwrite(str(output_dir / f"depth_{i:03d}.png"), depth_mm)

            robot_poses.append(pose)
            print(f"  -> 已保存 (burst x{args.burst}, filtered)")
            i += 1

    cv2.destroyAllWindows()

    if robot:
        if not args.no_drag:
            robot.stop_drag()
        robot.close()
    camera.stop()

    if robot_poses:
        # 保存为 (N, 6) 数组 [x,y,z,rx,ry,rz] mm/deg
        np.save(str(output_dir / "robot_poses.npy"),
                np.array(robot_poses, dtype=np.float64))
        config["num_captured"] = len(robot_poses)
        with open(output_dir / "capture_config.json", "w") as f:
            json.dump(config, f, indent=2)
        print(f"\n[完成] {len(robot_poses)} 帧")
        print(f"  下一步: python reconstruct_tsdf.py -i {output_dir} "
              f"--hand-eye calib_result/hand_eye_result.json")
    else:
        print("\n[取消] 未拍摄任何帧")


def _run_auto_scan(camera, output_dir, args):
    """多锚点扫描: 用户拖 N 个关键视角 → 自动插值拍摄"""
    num_anchors = args.num_anchors
    num_segments = num_anchors if args.close_loop else num_anchors - 1
    frames_per_seg = max(1, args.num_frames // num_segments)
    n_total = num_segments * frames_per_seg + 1

    print(f"\n{'='*55}")
    print(f"  多锚点拖拽扫描 ({num_anchors} 个锚点)")
    print(f"  每段 {frames_per_seg} 帧, 共 {n_total} 帧")
    print(f"  速度: {args.scan_speed}%")
    print(f"{'='*55}")

    # ── 连接机械臂 ──
    try:
        robot = DobotClient(args.robot_ip)
        robot.connect()
        robot.start_drag()
        print(f"  [拖拽模式] 你现在可以手动移动机械臂了")
    except Exception as e:
        print(f"[错误] 机械臂连接失败: {e}")
        return

    # ── 实时预览弹窗 ──
    cv2.namedWindow("Auto Scan", cv2.WINDOW_NORMAL)
    got_frame = False
    for _ in range(20):
        c, d = camera.grab_rgbd()
        if c is not None:
            got_frame = True; break
        time.sleep(0.15)
    if not got_frame:
        print("  [错误] 相机无法获取画面")
        robot.stop_drag(); cv2.destroyAllWindows(); robot.close(); camera.stop(); return
    print(f"\n  [相机画面已弹出] Auto Scan 窗口")

    # ── 拖拽标定 N 个锚点 ──
    anchors = []
    for k in range(num_anchors):
        label = (f"[锚点{k+1}/{num_anchors}]" if num_anchors > 2
                 else ["[正面]", "[背面]"][k])
        print(f"\n  >>> 拖拽机械臂到 {label} <<<")
        print(f"  >>> 放置好→在【终端】按 Enter <<<")
        while True:
            c, d = camera.grab_rgbd()
            if c is not None:
                dis = c.copy()
                cv2.putText(dis, f"{label} - 终端按 Enter 确认",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Auto Scan", dis)
            cv2.waitKey(30)
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b'\r', b'\n'):
                    break
                elif ch == b'q':
                    robot.stop_drag(); cv2.destroyAllWindows(); robot.close(); camera.stop(); return
        p = robot.get_pose_mm_deg()
        anchors.append(p)
        print(f"  {label} TCP=[{p[0]:.0f},{p[1]:.0f},{p[2]:.0f}]mm "
              f"R=[{p[3]:.1f},{p[4]:.1f},{p[5]:.1f}]°")

    # ── 退出拖拽, 重新使能 ──
    robot.stop_drag()
    time.sleep(0.5)
    print(f"  重新使能...")
    robot._dash.PowerOn(); time.sleep(0.5)
    er = str(robot._dash.EnableRobot())
    print(f"  EnableRobot: {er.strip()}")
    time.sleep(0.5)

    # ── 插值生成位姿 ──
    poses = _interpolate_poses(anchors, frames_per_seg, close_loop=args.close_loop)
    n_total = len(poses)

    print(f"\n  插值位姿 ({num_anchors} 锚点 × {frames_per_seg} 帧/段 = {n_total} 帧):")
    for i, p in enumerate(poses):
        seg_idx = min(i // frames_per_seg, num_segments - 1)
        next_idx = (seg_idx + 1) % num_anchors if args.close_loop else seg_idx + 1
        print(f"    [{i}] A{seg_idx}→A{next_idx} "
              f"P=[{p[0]:.0f},{p[1]:.0f},{p[2]:.0f}]mm "
              f"R=[{p[3]:.1f},{p[4]:.1f},{p[5]:.1f}]°")

    # ── 回到第一个锚点 ──
    print(f"\n  回到起点...")
    try:
        robot.mov_j(anchors[0], speed=max(args.scan_speed, 15))
    except Exception as e:
        print(f"  [警告] {e}")
    time.sleep(0.5)

    # ── 逐点拍摄 ──
    print(f"\n  ╔══════════════════════════════════╗")
    print(f"  ║ c=拍摄  s=跳过  q=退出        ║")
    print(f"  ╚══════════════════════════════════╝")

    rec = []
    fid = 0

    for i, pos in enumerate(poses):
        print(f"  [{i+1}/{n_total}] → P=[{pos[0]:.0f},{pos[1]:.0f},{pos[2]:.0f}]mm "
              f"R=[{pos[3]:.1f},{pos[4]:.1f},{pos[5]:.1f}]° ...",
              end=" ", flush=True)
        try:
            robot.mov_j(pos, speed=args.scan_speed)
            print("到")
        except Exception as e:
            print(f"跳过: {e}")
            continue
        time.sleep(0.3)

        # 预览循环
        while True:
            c, d = camera.grab_rgbd()
            if c is not None:
                dis = c.copy()
                cv2.putText(dis, f"Pos {i+1}/{n_total} : [c]apture [s]kip [q]uit",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if d is not None:
                    ok, ratio, info = _check_depth_quality(
                        d, args.depth_quality, args.depth_min, args.depth_max
                    )
                    qt = f"D:{info['d_min']:.1f}-{info['d_max']:.1f}m |{ratio*100:.0f}% " + ("OK" if ok else "LOW")
                    cv2.putText(dis, qt, (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if ok else (0, 0, 255), 2)
                cv2.imshow("Auto Scan", dis)
            key = cv2.waitKey(40) & 0xFF

            if key == ord('c'):
                c_shoot, d_shoot = _capture_burst(camera, args.burst)
                if c_shoot is None or d_shoot is None:
                    print("  失败"); continue
                ok, ratio, info = _check_depth_quality(
                    d_shoot, args.depth_quality, args.depth_min, args.depth_max
                )
                print(f"    拍[{fid}] D={info['d_min']:.2f}-{info['d_max']:.2f}m "
                      f"valid={ratio*100:.0f}% {'PASS' if ok else 'LOW'}")
                if not ok:
                    print(f"    警告: 质量不足, 必要时 [r] 回退 或 [c] 强制")
                d_clean = _depth_median_filter(d_shoot)
                cv2.imwrite(str(output_dir / f"color_{fid:03d}.png"), c_shoot)
                cv2.imwrite(str(output_dir / f"depth_{fid:03d}.png"),
                            (d_clean * 1000.0).astype(np.uint16))
                try:
                    act = robot.get_pose_mm_deg(); rec.append(act)
                    print(f"    TCP=[{act[0]:.0f},{act[1]:.0f},{act[2]:.0f}]mm")
                except Exception:
                    rec.append(pos); print(f"    TCP=pos")
                fid += 1; break
            elif key == ord('r'):
                if fid > 0:
                    fid -= 1; rec.pop()
                    for suf in [f"color_{fid:03d}.png", f"depth_{fid:03d}.png"]:
                        fp = output_dir / suf
                        if fp.exists(): fp.unlink()
                    print(f"    回退到 {fid}, 重拍当前视角")
                    continue
            elif key == ord('s'):
                print(f"    跳过"); break
            elif key == ord('q'):
                print(f"\n  用户退出")
                cv2.destroyAllWindows(); robot.close(); camera.stop(); return

    cv2.destroyAllWindows()

    # ── 回到起点 ──
    print(f"\n  回到起点...")
    try:
        robot.mov_j(anchors[0], speed=max(args.scan_speed, 15))
    except Exception as e:
        print(f"  [警告] {e}")

    robot.close(); camera.stop()

    if rec:
        np.save(str(output_dir / "robot_poses.npy"), np.array(rec, dtype=np.float64))
        with open(output_dir / "capture_config.json", "w") as f:
            json.dump({"mode": "multi_anchor", "num_frames": len(rec),
                       "num_anchors": num_anchors,
                       "width": camera.width, "height": camera.height}, f, indent=2)
        print(f"\n[完成] {len(rec)} 帧 → {output_dir}")
    else:
        print("\n[取消] 无帧")


def _run_turntable(camera, output_dir, args):
    """转台模式 — 回退方案"""
    config = {
        "mode": "turntable",
        "num_frames": args.num_frames,
        "angle_step": args.step,
        "width": camera.width,
        "height": camera.height,
        "depth_scale": 1000.0,
    }
    print(f"\n{'='*50}")
    print(f"  转台模式: {args.num_frames} 帧, 步进 {args.step}°")
    print(f"  [注意] 位姿为理想化假设，非手眼标定")
    print(f"{'='*50}")

    captured = []
    for i in range(args.num_frames):
        angle = i * args.step
        print(f"\n[{i+1}/{args.num_frames}] 角度 {angle:.0f}°")
        input("  按 Enter 拍摄 > ")

        # Burst 去噪
        color, depth_m = _capture_burst(camera, args.burst)
        if color is None or depth_m is None:
            print("  [警告] 失败")
            continue

        # 质量检查
        ok, ratio, info = _check_depth_quality(
            depth_m, args.depth_quality, args.depth_min, args.depth_max
        )
        print(f"  D={info['d_min']:.2f}-{info['d_max']:.2f}m valid={ratio*100:.0f}% {'OK' if ok else 'LOW'}")

        # 深度滤波
        depth_clean = _depth_median_filter(depth_m)

        cv2.imwrite(str(output_dir / f"color_{i:03d}.png"), color)
        depth_mm = (depth_clean * 1000.0).astype(np.uint16)
        cv2.imwrite(str(output_dir / f"depth_{i:03d}.png"), depth_mm)
        captured.append(i)

    camera.stop()

    if captured:
        # 转台模式下生成理想化位姿 (直接保存为 poses.npy)
        import open3d as o3d
        poses = _compute_turntable_poses(len(captured), args.step)
        np.save(str(output_dir / "poses.npy"), poses)
        config["num_captured"] = len(captured)
        with open(output_dir / "capture_config.json", "w") as f:
            json.dump(config, f, indent=2)
        print(f"\n[完成] {len(captured)} 帧")


def _compute_turntable_poses(num_angles, angle_step_deg):
    """理想化转台位姿"""
    poses = []
    for i in range(num_angles):
        theta = np.radians(i * angle_step_deg)
        eye = np.array([np.sin(theta), 0.0, np.cos(theta)]) * 0.5
        center = np.array([0.0, 0.0, 0.0])
        up = np.array([0.0, 1.0, 0.0])
        z = (eye - center) / np.linalg.norm(eye - center)
        x = np.cross(up, z)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        cam_pose = np.eye(4)
        cam_pose[:3, 0] = x
        cam_pose[:3, 1] = y
        cam_pose[:3, 2] = z
        cam_pose[:3, 3] = eye
        poses.append(cam_pose)
    return np.stack(poses, axis=0)


if __name__ == "__main__":
    main()
