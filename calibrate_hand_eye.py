#!/usr/bin/env python3
"""
手眼标定脚本 (Eye-in-Hand) — 自动读取 Dobot 机械臂位姿
=====================================================
相机固定在机械臂末端（夹爪上方），通过拍摄固定标定板，
自动读取机械臂 TCP 位姿，求解相机到末端法兰的变换矩阵。

原理 (AX = XB):
  T_gripper2base[i] @ X @ T_target2cam[i] = T_gripper2base[j] @ X @ T_target2cam[j]
  → A = inv(T_gripper2base[i]) @ T_gripper2base[j]
  → B = T_target2cam[i] @ inv(T_target2cam[j])
  → AX = XB, X = T_cam2gripper（相机在夹爪下的位姿）

标定流程:
  1. 固定标定板在相机视野内
  2. 机械臂进入拖拽模式
  3. 拖动到 N 个不同位姿（>=10 推荐），按 s 保存
  4. 自动读取机器人位姿 + 拍摄 + 检测标定板
  5. 求解 AX=XB 并输出结果

用法:
  python calibrate_hand_eye.py                           # 默认 ChArUco 板
  python calibrate_hand_eye.py --board chessboard --cols 9 --rows 6 --size 0.025
  python calibrate_hand_eye.py --robot-ip 192.168.5.1 -o my_calib

依赖 (anygrasp 环境已有 open3d opencv scipy numpy):
  pip install pyorbbecsdk   # 奥比中光相机驱动

输出:
  calib_result/
  ├── hand_eye_result.json  # T_cam2gripper + T_gripper_cam + 误差报告
  ├── samples/              # 标定样本 (JSON + PNG)
  └── intrinsics.json       # 相机内参
"""

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------- Dobot SDK 路径 ----------
_DOBOT_SDK = Path(__file__).resolve().parent / "dobot-SDK" / "TCP-IP-Python-V4"
if _DOBOT_SDK.exists():
    sys.path.insert(0, str(_DOBOT_SDK))
    from dobot_api import DobotApiDashboard
else:
    DobotApiDashboard = None  # 开发机上无 SDK


# ============================================================
# Dobot 机械臂 TCP 客户端
# ============================================================

class DobotClient:
    """Dobot V4 TCP/IP 客户端，自动读取末端位姿"""

    def __init__(self, ip="192.168.1.100", port=29999):
        if DobotApiDashboard is None:
            raise RuntimeError(
                f"Dobot SDK 未找到。请确认 {_DOBOT_SDK} 目录存在。\n"
                "如需在无机械臂环境测试，请使用 --no-robot 参数。"
            )
        self.ip = ip
        self.port = port
        self._dash = None

    def connect(self):
        self._dash = DobotApiDashboard(self.ip, self.port)
        print(f"[Dobot] 已连接 {self.ip}:{self.port}")
        print(f"  ClearError:  {self._dash.ClearError()}")
        print(f"  EnableRobot: {self._dash.EnableRobot()}")
        time.sleep(1.0)

    def get_pose_mm_deg(self):
        """
        读取末端位姿。
        返回 [x, y, z, rx, ry, rz] — 平移 mm, 旋转 deg (外旋 XYZ)。
        """
        reply = self._dash.GetPose()
        nums = re.findall(r"-?\d+\.?\d*", reply)
        if len(nums) < 6:
            raise RuntimeError(f"无法解析位姿: {reply}")
        return [float(x) for x in nums[-6:]]

    def start_drag(self):
        print(f"[Dobot] 进入拖拽模式: {self._dash.StartDrag()}")

    def stop_drag(self):
        print(f"[Dobot] 退出拖拽模式: {self._dash.StopDrag()}")

    def close(self):
        if self._dash:
            self._dash.close()
            print("[Dobot] 已断开连接")


# ============================================================
# 奥比中光相机 (pyorbbecsdk)
# ============================================================

try:
    from pyorbbecsdk import Config, OBFormat, OBSensorType, Pipeline
except ImportError:
    Config = None
    Pipeline = None
    OBFormat = None
    OBSensorType = None


class OrbbecCamera:
    def __init__(self, width=0, height=0):
        self.width = width
        self.height = height
        self._pipeline = None
        self.intrinsics = None

    def start(self):
        if Pipeline is None:
            raise ImportError("pyorbbecsdk 未安装。请在 anygrasp 环境下运行: pip install pyorbbecsdk")
        pipeline = Pipeline()
        config = Config()
        profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        if profile_list is None:
            raise RuntimeError("未找到彩色传感器")

        color_profile = profile_list.get_default_video_stream_profile()
        config.enable_stream(color_profile)
        pipeline.start(config)
        self._pipeline = pipeline

        # 从实际 stream profile 读取分辨率（不从 SDK 内参读，容易失败）
        self.width = color_profile.get_width()
        self.height = color_profile.get_height()
        self.intrinsics = {
            "width": self.width, "height": self.height,
            "fx": self.width * 0.8,
            "fy": self.width * 0.8,
            "cx": self.width / 2.0,
            "cy": self.height / 2.0,
        }
        print(f"[相机] 已启动 {self.width}x{self.height}")

    def read_bgr(self):
        if self._pipeline is None:
            return None
        frames = self._pipeline.wait_for_frames(1000)
        if frames is None:
            return None
        color = frames.get_color_frame()
        if color is None:
            return None
        fmt = color.get_format()
        data = np.frombuffer(color.get_data(), dtype=np.uint8)
        width, height = color.get_width(), color.get_height()
        if fmt == OBFormat.RGB:
            img = data.reshape((height, width, 3))
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if fmt == OBFormat.BGR:
            return data.reshape((height, width, 3)).copy()
        if fmt == OBFormat.MJPG:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        return None

    def stop(self):
        if self._pipeline:
            self._pipeline.stop()
            print("[相机] 已关闭")


# ============================================================
# 标定板检测 (ChArUco + 棋盘格)
# ============================================================

class BoardDetector:
    """
    标定板检测器，支持 ChArUco 和普通棋盘格。

    ChArUco 参数:
      --board charuco --squares-x 11 --squares-y 8
      --square-length 0.019 --marker-length 0.015
      --aruco-dict DICT_5X5_250

    棋盘格参数:
      --board chessboard --cols 9 --rows 6 --size 0.025
    """

    def __init__(self, board_type, board_cfg):
        self.board_type = board_type
        self.board_cfg = board_cfg
        self._init_board()

    def _init_board(self):
        if self.board_type == "charuco":
            self._init_charuco()
        else:
            self._init_chessboard()

    def _init_charuco(self):
        cfg = self.board_cfg
        dict_name = cfg.get("aruco_dict", "DICT_5X5_1000")
        dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, dict_name)
        )
        self.board = cv2.aruco.CharucoBoard(
            (cfg["squares_x"], cfg["squares_y"]),
            cfg["square_length"],
            cfg["marker_length"],
            dictionary,
        )
        # OpenCV 标准布局（非 calib.io 旧版）
        if cfg.get("legacy_pattern", False) and hasattr(self.board, "setLegacyPattern"):
            self.board.setLegacyPattern(True)
        self.dictionary = dictionary
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._aruco_detector = cv2.aruco.ArucoDetector(dictionary, params)
        if hasattr(cv2.aruco, "CharucoDetector"):
            cp = cv2.aruco.CharucoParameters()
            cp.tryRefineMarkers = False  # 关闭 refine，避免误匹配
            self._charuco_detector = cv2.aruco.CharucoDetector(
                self.board, cp, params
            )
        else:
            self._charuco_detector = None

    def _init_chessboard(self):
        cfg = self.board_cfg
        cols, rows = cfg["cols"], cfg["rows"]
        size = cfg["square_size"]
        self.pattern_points = np.zeros((cols * rows, 3), np.float32)
        self.pattern_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        self.pattern_points *= size

    def detect(self, image_bgr, camera_matrix, dist_coeffs):
        """
        检测标定板，返回 (rvec, tvec)。
        失败返回 (None, None)。
        rvec, tvec 满足: X_cam = R * X_board + t
        """
        if self.board_type == "charuco":
            return self._detect_charuco(image_bgr, camera_matrix, dist_coeffs)
        else:
            return self._detect_chessboard(image_bgr, camera_matrix, dist_coeffs)

    def _detect_charuco(self, image_bgr, camera_matrix, dist_coeffs):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # 统计方法使用情况
        self.__dict__.setdefault("_method_counts", {"A": 0, "B": 0})

        # 方法 A：CharucoDetector.detectBoard
        result = self._charuco_detector.detectBoard(gray)
        if len(result) == 4:
            charuco_corners, charuco_ids, marker_corners, marker_ids = result
        else:
            charuco_corners, charuco_ids = result
            marker_corners, marker_ids = None, None

        if charuco_corners is not None and charuco_ids is not None and len(charuco_corners) >= 6:
            obj_points, img_points = self.board.matchImagePoints(
                charuco_corners, charuco_ids
            )
            if obj_points is not None and img_points is not None and len(obj_points) >= 6:
                ok, rvec, tvec = cv2.solvePnP(
                    obj_points, img_points, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
                if ok:
                    self._method_counts["A"] += 1
                    return rvec, tvec

        # 方法 B：备选 —— 直接用 ArUco 标记角点做 PnP
        marker_corners, marker_ids, _ = self._aruco_detector.detectMarkers(gray)
        if marker_ids is None or len(marker_ids) < 2:
            return None, None

        board_ids = self.board.getIds().flatten()
        board_obj = self.board.getObjPoints()
        id_to_obj = {int(i): pts for i, pts in zip(board_ids, board_obj)}

        img_pts_list = []
        obj_pts_list = []
        for i in range(len(marker_ids)):
            mid = int(marker_ids[i].item())
            if mid not in id_to_obj:
                continue
            corners_2d = marker_corners[i].reshape(4, 2)
            corners_3d = id_to_obj[mid]
            img_pts_list.append(corners_2d)
            obj_pts_list.append(corners_3d)

        if len(img_pts_list) < 2:
            return None, None

        all_img = np.vstack(img_pts_list).astype(np.float32)
        all_obj = np.vstack(obj_pts_list).astype(np.float32)

        ok, rvec, tvec = cv2.solvePnP(
            all_obj, all_img, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if ok:
            self._method_counts["B"] += 1
        return (rvec, tvec) if ok else (None, None)

    def _detect_chessboard(self, image_bgr, camera_matrix, dist_coeffs):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        cols, rows = self.board_cfg["cols"], self.board_cfg["rows"]
        ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if not ret:
            return None, None

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        _, rvec, tvec = cv2.solvePnP(
            self.pattern_points, corners, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        return rvec, tvec

    def draw(self, image_bgr, rvec, tvec):
        """在图像上绘制检测结果"""
        vis = image_bgr.copy()
        if self.board_type == "charuco":
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            result = self._charuco_detector.detectBoard(gray)
            if len(result) == 4:
                charuco_corners, charuco_ids, _, marker_ids = result
            else:
                charuco_corners, charuco_ids = result
                marker_ids = None
            if charuco_corners is not None and charuco_ids is not None:
                cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids)
            elif marker_ids is not None and len(marker_ids) > 0:
                # 备选：绘制检测到的标记边框
                mc, mi, _ = self._aruco_detector.detectMarkers(gray)
                if mi is not None and len(mi) > 0:
                    cv2.aruco.drawDetectedMarkers(vis, mc, mi)
        else:
            cols, rows = self.board_cfg["cols"], self.board_cfg["rows"]
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
            if ret:
                cv2.drawChessboardCorners(vis, (cols, rows), corners, ret)

        if rvec is not None and tvec is not None:
            cv2.drawFrameAxes(
                vis, np.eye(3), np.zeros((1, 5)), rvec, tvec, 0.05
            )
        return vis


# ============================================================
# 手眼标定求解 (OpenCV)
# ============================================================

def solve_hand_eye(samples, filter_threshold_mm=None):
    """
    使用 OpenCV calibrateHandEye 求解。
    输入 samples: [{"robot_pose": [x,y,z,rx,ry,rz], "board_rvec":..., "board_tvec":...}, ...]
    filter_threshold_mm: 剔除误差超过此值的样本后重新求解（None=不剔除）

    返回:
      result: { "T_cam2gripper", "T_gripper_cam", "metrics", "best_method", ... }
    """
    from scipy.spatial.transform import Rotation as R

    euler_order = "xyz"

    def _solve_with(s):
        """对给定样本列表求解，返回 (best_name, T_cam2gripper, all_results)"""
        R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
        for s_ in s:
            pose = s_["robot_pose"]
            t_m = np.array(pose[:3]) / 1000.0
            r = R.from_euler(euler_order, pose[3:], degrees=True)
            T = np.eye(4)
            T[:3, :3] = r.as_matrix()
            T[:3, 3] = t_m
            R_g2b.append(T[:3, :3])
            t_g2b.append(T[:3, 3])
            rv = np.array(s_["board_rvec"], dtype=np.float64).reshape(3, 1)
            tv = np.array(s_["board_tvec"], dtype=np.float64).reshape(3, 1)
            Rt, _ = cv2.Rodrigues(rv)
            R_t2c.append(Rt)
            t_t2c.append(tv)

        methods = {
            "TSAI": cv2.CALIB_HAND_EYE_TSAI,
            "PARK": cv2.CALIB_HAND_EYE_PARK,
            "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
            "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
            "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
        }
        results = {}
        for name, mid in methods.items():
            try:
                Rc, tc = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=mid)
            except Exception:
                continue
            T_c2g = np.eye(4)
            T_c2g[:3, :3] = Rc
            T_c2g[:3, 3] = tc.reshape(3)
            metrics = _compute_metrics(s, T_c2g, euler_order)
            results[name] = {"T_cam2gripper": T_c2g, "T_gripper_cam": np.linalg.inv(T_c2g), "metrics": metrics}
        if not results:
            raise RuntimeError("所有手眼标定方法均失败")
        best = min(results, key=lambda k: results[k]["metrics"]["board_std_m"])
        return best, results[best]["T_cam2gripper"], results

    # ── 第一轮求解 ──
    best_name, T_cam2gripper, all_results = _solve_with(samples)
    best_data = all_results[best_name]
    per_errors = np.array(best_data["metrics"]["per_sample_error_m"]) * 1000  # mm

    # 打印每样本误差
    print(f"\n  {'ID':>4s}  {'误差(mm)':>9s}")
    print(f"  {'─'*4}  {'─'*9}")
    for i, (s, e) in enumerate(zip(samples, per_errors)):
        marker = " <<<" if filter_threshold_mm and e > filter_threshold_mm else ""
        print(f"  {i:4d}  {e:9.2f}{marker}")
    print(f"  {'─'*4}  {'─'*9}")
    print(f"  {'std':>4s}  {np.std(per_errors):9.2f}")
    print(f"  {'mean':>4s}  {np.mean(per_errors):9.2f}")

    # ── 第二轮：剔除离群 → 重新求解 ──
    if filter_threshold_mm and filter_threshold_mm > 0:
        kept = [(i, s) for i, (s, e) in enumerate(zip(samples, per_errors)) if e <= filter_threshold_mm]
        removed = len(samples) - len(kept)
        if removed > 0 and len(kept) >= 3:
            print(f"\n  剔除 {removed} 个离群样本 (误差 > {filter_threshold_mm} mm), 剩余 {len(kept)}")
            kept_samples = [ks for _, ks in kept]
            best_name, T_cam2gripper, all_results = _solve_with(kept_samples)
            best_data = all_results[best_name]
            per_errors = np.array(best_data["metrics"]["per_sample_error_m"]) * 1000
            print(f"\n  剔除后每样本误差:")
            print(f"  {'ID':>4s}  {'误差(mm)':>9s}")
            print(f"  {'─'*4}  {'─'*9}")
            for (orig_id, _), e in zip(kept, per_errors):
                print(f"  {orig_id:4d}  {e:9.2f}")
            print(f"  {'─'*4}  {'─'*9}")
            print(f"  {'std':>4s}  {np.std(per_errors):9.2f}")
            print(f"  {'mean':>4s}  {np.mean(per_errors):9.2f}")
        elif removed == 0:
            print(f"\n  无离群样本需要剔除")

    return {
        "num_samples": len(samples),
        "best_method": best_name,
        "T_cam2gripper": T_cam2gripper,
        "T_gripper_cam": np.linalg.inv(T_cam2gripper),
        "metrics": best_data["metrics"],
        "all_methods": {n: d["metrics"] for n, d in all_results.items()},
    }


def _compute_metrics(samples, T_cam2gripper, euler_order):
    """通过标定板在基座坐标系中位置的一致性评估标定质量。"""
    from scipy.spatial.transform import Rotation as R

    positions = []
    for s in samples:
        pose = s["robot_pose"]
        t_m = np.array(pose[:3]) / 1000.0
        rot = R.from_euler(euler_order, pose[3:], degrees=True)
        T_g2b = np.eye(4)
        T_g2b[:3, :3] = rot.as_matrix()
        T_g2b[:3, 3] = t_m

        rv = np.array(s["board_rvec"], dtype=np.float64).reshape(3, 1)
        tv = np.array(s["board_tvec"], dtype=np.float64).reshape(3, 1)
        R_t2c, _ = cv2.Rodrigues(rv)
        T_t2c = np.eye(4)
        T_t2c[:3, :3] = R_t2c
        T_t2c[:3, 3] = tv.reshape(3)

        T_base_target = T_g2b @ T_cam2gripper @ T_t2c
        positions.append(T_base_target[:3, 3])

    pos = np.array(positions)
    mean = pos.mean(axis=0)
    errors = np.linalg.norm(pos - mean, axis=1)
    return {
        "board_std_m": float(errors.std()),
        "board_mean_error_m": float(errors.mean()),
        "board_max_error_m": float(errors.max()),
        "per_sample_error_m": errors.tolist(),
    }


# ============================================================
# 主流程
# ============================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="手眼标定 (Eye-in-Hand) — 自动读取 Dobot 位姿",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # ChArUco 板 (默认, 11x8 15mm/12mm DICT_5X5_250)
  python calibrate_hand_eye.py

  # 普通棋盘格
  python calibrate_hand_eye.py --board chessboard --cols 9 --rows 6 --size 0.025

  # 无机械臂 (手动输入位姿)
  python calibrate_hand_eye.py --no-robot

  # 使用已保存的样本直接求解
  python calibrate_hand_eye.py --from-samples calib_result/samples --solve-only
        """
    )
    # 标定板
    parser.add_argument("--board", choices=["charuco", "chessboard"],
                        default="charuco", help="标定板类型 (默认 charuco)")
    # ChArUco
    parser.add_argument("--squares-x", type=int, default=11)
    parser.add_argument("--squares-y", type=int, default=8)
    parser.add_argument("--square-length", type=float, default=0.019,
                        help="ChArUco 格子边长 m (默认 0.019)")
    parser.add_argument("--marker-length", type=float, default=0.015,
                        help="ChArUco 标记边长 m (默认 0.015)")
    parser.add_argument("--aruco-dict", default="DICT_5X5_250")
    # 棋盘格
    parser.add_argument("--cols", type=int, default=9,
                        help="棋盘格内角列数 (默认 9)")
    parser.add_argument("--rows", type=int, default=6,
                        help="棋盘格内角行数 (默认 6)")
    parser.add_argument("--size", type=float, default=0.025,
                        help="棋盘格格子边长 m (默认 0.025)")
    # 机器人
    parser.add_argument("--robot-ip", default="192.168.1.100")
    parser.add_argument("--no-robot", action="store_true",
                        help="无机械臂，手动输入位姿")
    parser.add_argument("--no-drag", action="store_true",
                        help="不进入拖拽模式")
    # 输入输出
    parser.add_argument("-o", "--output", default="calib_result")
    parser.add_argument("--from-samples", default=None,
                        help="从已有样本目录直接求解 (跳过采集)")
    parser.add_argument("--solve-only", action="store_true",
                        help="配合 --from-samples 使用")
    parser.add_argument("--verify", action="store_true",
                        help="验证模式：加载已有标定结果，实时显示标定板在基座系下的位置")
    parser.add_argument("--calibrate-camera", action="store_true",
                        help="先用 ChArUco 板标定相机内参，保存到 intrinsics.json")
    parser.add_argument("--from-intrinsics-images", default=None,
                        help="直接从已有图像目录求解相机内参 (跳过采集)")
    parser.add_argument("--raw-intrinsics", action="store_true",
                        help="使用相机的原生内参，忽略 intrinsics.json")
    parser.add_argument("--filter-threshold", type=float, default=8.0,
                        help="剔除误差超过此值(mm)的样本后重新求解 (默认 8.0, 设为 0 禁用)")
    args = parser.parse_args()

    # ---------- 从已有图像求解内参 ----------
    if args.from_intrinsics_images:
        _solve_intrinsics_from_images(args)
        return

    # ---------- 相机标定模式 ----------
    if args.calibrate_camera:
        _calibrate_camera(args)
        return

    # ---------- 验证模式 ----------
    if args.verify:
        _verify_mode(args)
        return

    # ---------- 纯求解模式 ----------
    if args.from_samples and args.solve_only:
        samples_dir = Path(args.from_samples)
        samples = []
        for jf in sorted(samples_dir.glob("sample_*.json")):
            with open(jf) as f:
                samples.append(json.load(f))
        if len(samples) < 3:
            print(f"仅找到 {len(samples)} 个样本，需要 >= 3")
            return
        threshold = args.filter_threshold if args.filter_threshold > 0 else None
        result = solve_hand_eye(samples, filter_threshold_mm=threshold)
        _print_and_save(result, args.output)
        return

    # ---------- 标定板配置 ----------
    if args.board == "charuco":
        board_cfg = {
            "squares_x": args.squares_x,
            "squares_y": args.squares_y,
            "square_length": args.square_length,
            "marker_length": args.marker_length,
            "aruco_dict": args.aruco_dict,
            "legacy_pattern": False,  # OpenCV 标准布局
        }
    else:
        board_cfg = {
            "cols": args.cols,
            "rows": args.rows,
            "square_size": args.size,
        }

    # ---------- 连接相机 ----------
    print("=" * 55)
    print("  手眼标定 (Eye-in-Hand)")
    print("=" * 55)
    camera = OrbbecCamera()
    try:
        camera.start()
    except Exception as e:
        print(f"[错误] 相机启动失败: {e}")
        return

    # 获取相机矩阵 (3x3) 和畸变系数
    # 优先从标定文件加载，其次用相机默认内参
    # --raw-intrinsics 强制使用相机原生内参
    cam_intr = camera.intrinsics
    cur_w, cur_h = cam_intr["width"], cam_intr["height"]
    intr_path = Path(args.output) / "intrinsics.json"
    if not args.raw_intrinsics and intr_path.exists():
        with open(intr_path) as f:
            calib = json.load(f)
        calib_w, calib_h = calib["width"], calib["height"]
        sx, sy = cur_w / calib_w, cur_h / calib_h
        camera_matrix = np.array([
            [calib["fx"] * sx, 0, calib["cx"] * sx],
            [0, calib["fy"] * sy, calib["cy"] * sy],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.array(calib.get("dist", [0,0,0,0,0]), dtype=np.float64)
        print(f"[相机] 加载标定内参 ({calib_w}x{calib_h}→{cur_w}x{cur_h}, "
              f"误差 {calib.get('reprojection_error_px', '?'):.2f}px)")
    else:
        camera_matrix = np.array([
            [cam_intr["fx"], 0, cam_intr["cx"]],
            [0, cam_intr["fy"], cam_intr["cy"]],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        print(f"[相机] 使用原生内参 ({cur_w}x{cur_h}, "
              f"fx={cam_intr['fx']:.1f}, fy={cam_intr['fy']:.1f})")

    # ---------- 连接机械臂 ----------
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
            robot = None

    # ---------- 标定板检测器 ----------
    detector = BoardDetector(args.board, board_cfg)

    # ---------- 采集样本 ----------
    samples_dir = Path(args.output) / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    # 找到下一个 ID
    existing = list(samples_dir.glob("sample_*.json"))
    next_id = 0
    if existing:
        ids = []
        for p in existing:
            try:
                ids.append(int(p.stem.split("_")[1]))
            except (IndexError, ValueError):
                continue
        next_id = max(ids) + 1 if ids else len(existing)

    print(f"\n  标定板: {args.board}")
    if args.board == "charuco":
        print(f"    格子: {args.squares_x}x{args.squares_y}, "
              f"边长: {args.square_length*1000:.0f}mm, "
              f"标记: {args.marker_length*1000:.0f}mm")
    else:
        print(f"    角点: {args.cols}x{args.rows}, 边长: {args.size*1000:.0f}mm")
    print(f"  输出:   {args.output}")
    print(f"  机器人: {'TCP ' + args.robot_ip if robot else '手动输入'}")
    print(f"\n  操作:")
    if robot and not args.no_drag:
        print("    拖拽机械臂到不同位姿，按 [s] 保存样本")
    else:
        print("    移动机械臂到位姿后按 [s]，输入末端位姿(或Enter自动读取)")
    print("    按 [q] 退出并求解")
    print(f"    当前已有 {len(existing)} 个样本，从 id={next_id} 继续\n")

    cv2.namedWindow("Hand-Eye Calibration", cv2.WINDOW_NORMAL)

    sample_id = next_id
    while True:
        frame = camera.read_bgr()
        if frame is None:
            continue

        # 检测
        rvec, tvec = detector.detect(frame, camera_matrix, dist_coeffs)
        vis = detector.draw(frame,
                            rvec if rvec is not None else np.zeros((3, 1)),
                            tvec if tvec is not None else np.zeros((3, 1)))

        # 显示状态
        robot_pose = None
        if robot:
            try:
                robot_pose = robot.get_pose_mm_deg()
            except Exception:
                pass

        status = f"id={sample_id}  samples={len(samples)}  "
        if robot_pose:
            status += f"TCP=[{robot_pose[0]:.0f},{robot_pose[1]:.0f},{robot_pose[2]:.0f}]mm"
        else:
            status += "robot: --"
        if rvec is not None:
            status += "  [OK] 按S采集"
        else:
            status += "  [搜索标定板]"

        cv2.putText(vis, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)

        # 状态提示更醒目
        if rvec is not None:
            cv2.putText(vis, "READY - Press [S]", (10, vis.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("Hand-Eye Calibration", vis)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            print(f"  [按键] 收到 s 键", flush=True)
            if rvec is None:
                print(f"  [跳过] 未检测到标定板", flush=True)
                continue

            # 读取机器人位姿
            if robot:
                try:
                    robot_pose = robot.get_pose_mm_deg()
                except Exception:
                    robot_pose = None

            if robot_pose is None:
                # 手动输入
                print(f"\n  请输入末端位姿 (x y z rx ry rz):")
                inp = input("  > ").strip()
                if inp.lower() in ("skip", ""):
                    print("  已跳过")
                    continue
                try:
                    robot_pose = [float(x) for x in inp.split()]
                    if len(robot_pose) != 6:
                        raise ValueError
                except ValueError:
                    print("  格式错误，需要 6 个数")
                    continue

            # 保存样本
            img_name = f"sample_{sample_id:04d}.png"
            cv2.imwrite(str(samples_dir / img_name), frame)

            meta = {
                "id": sample_id,
                "timestamp": datetime.now().isoformat(),
                "image": img_name,
                "robot_pose": robot_pose,
                "board_rvec": rvec.reshape(-1).tolist(),
                "board_tvec": tvec.reshape(-1).tolist(),
            }
            with open(samples_dir / f"sample_{sample_id:04d}.json", "w") as f:
                json.dump(meta, f, indent=2)

            samples.append(meta)
            print(f"  [已保存] sample_{sample_id:04d}  "
                  f"pose=[{robot_pose[0]:.0f},{robot_pose[1]:.0f},{robot_pose[2]:.0f}]mm  "
                  f"(共 {len(samples)} 个)")
            sample_id += 1

    cv2.destroyAllWindows()

    # 清理硬件
    if robot:
        if not args.no_drag:
            robot.stop_drag()
        robot.close()
    camera.stop()

    # ---------- 求解 ----------
    n = len(samples)
    if n < 3:
        print(f"\n[取消] 仅 {n} 个样本，需要 >= 3")
        return

    print(f"\n{'='*55}")
    print(f"[求解] {n} 个样本，计算 AX=XB ...")
    mc = detector._method_counts if hasattr(detector, '_method_counts') else {}
    if mc:
        print(f"  检测方法: ChArUco={mc.get('A',0)}次, 标记PnP={mc.get('B',0)}次")
    threshold = args.filter_threshold if args.filter_threshold > 0 else None
    result = solve_hand_eye(samples, filter_threshold_mm=threshold)
    _print_and_save(result, args.output)


def _solve_intrinsics_from_images(args):
    """从已有图像目录直接求解相机内参（跳过采集）。"""
    img_dir = Path(args.from_intrinsics_images)
    image_paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))
    if len(image_paths) < 5:
        print(f"[取消] 仅 {len(image_paths)} 张图像，需要 >= 5")
        return

    board_cfg = {
        "squares_x": args.squares_x,
        "squares_y": args.squares_y,
        "square_length": args.square_length,
        "marker_length": args.marker_length,
        "aruco_dict": args.aruco_dict,
        "legacy_pattern": False,
    }
    detector = BoardDetector("charuco", board_cfg)

    print(f"  从 {len(image_paths)} 张图像求解内参...")
    all_corners, all_ids, img_size = _detect_charuco_from_images(detector, image_paths)
    if all_corners is None:
        return
    _calibrate_and_save_intrinsics(all_corners, all_ids, img_size, args.output)


def _detect_charuco_from_images(detector, image_paths):
    """从磁盘图像检测 ChArUco 角点，返回 (corners_list, ids_list, img_size)。"""
    all_corners = []
    all_ids = []
    img_size = None
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        result = detector._charuco_detector.detectBoard(gray)
        if len(result) == 4:
            cc, ci, _, _ = result
        else:
            cc, ci = result
        if cc is not None and ci is not None and len(cc) >= 6:
            all_corners.append(cc)
            all_ids.append(ci)
            img_size = (gray.shape[1], gray.shape[0])
    if len(all_corners) < 5:
        print(f"[取消] 仅 {len(all_corners)} 张有效 ChArUco 图像，需要 >= 5")
        return None, None, None
    print(f"  有效图像: {len(all_corners)}, 分辨率: {img_size[0]}x{img_size[1]}")
    return all_corners, all_ids, img_size


def _calibrate_and_save_intrinsics(all_corners, all_ids, img_size, output_dir):
    """用 ChArUco 角点标定内参并保存。"""
    h, w = img_size[1], img_size[0]
    detector = None  # will use board from corners

    # 用 matchImagePoints 获取 3D-2D 对应，再用 calibrateCamera
    # 需要 board 对象，从已有 board_cfg 重建
    # 这里直接用 calibrateCamera（等价于已移除的 calibrateCameraCharuco）

    all_obj_pts = []
    all_img_pts = []
    # 重建 board 用于 matchImagePoints
    board = cv2.aruco.CharucoBoard(
        (11, 8), 0.019, 0.015,
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250),
    )

    for corners, ids in zip(all_corners, all_ids):
        obj_pts, img_pts = board.matchImagePoints(corners, ids)
        if obj_pts is not None and img_pts is not None and len(obj_pts) >= 6:
            all_obj_pts.append(obj_pts)
            all_img_pts.append(img_pts)

    init_mtx = np.array([
        [w * 1.2, 0, w / 2],
        [0, w * 1.2, h / 2],
        [0, 0, 1],
    ], dtype=np.float64)

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        all_obj_pts, all_img_pts, (w, h),
        cameraMatrix=init_mtx,
        distCoeffs=np.zeros(5),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS
             | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_FIX_PRINCIPAL_POINT,
    )

    if not ret:
        print("[错误] 标定失败")
        return

    errs = []
    for i in range(len(all_obj_pts)):
        proj, _ = cv2.projectPoints(all_obj_pts[i], rvecs[i], tvecs[i], mtx, dist)
        proj = proj.reshape(-1, 2)
        img_pts = all_img_pts[i].reshape(-1, 2)
        errs.append(np.linalg.norm(img_pts - proj, axis=1).mean())
    mean_err = float(np.mean(errs))

    print(f"  重投影误差: {mean_err:.3f} px")
    print(f"  fx={mtx[0,0]:.2f}, fy={mtx[1,1]:.2f}")
    print(f"  cx={mtx[0,2]:.2f}, cy={mtx[1,2]:.2f}")

    if mean_err > 3.0:
        print(f"\n[警告] 重投影误差偏高 ({mean_err:.1f}px)")
        yn = input("  仍要保存吗？ [y/N] ").strip().lower()
        if yn != "y":
            print("  已放弃")
            return

    out = {
        "width": w, "height": h,
        "fx": float(mtx[0, 0]), "fy": float(mtx[1, 1]),
        "cx": float(mtx[0, 2]), "cy": float(mtx[1, 2]),
        "dist": dist.flatten().tolist(),
        "reprojection_error_px": mean_err,
        "num_frames": len(all_corners),
    }
    path = Path(output_dir) / "intrinsics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  已保存: {path}")


def _calibrate_camera(args):
    """ChArUco 相机内参标定。先保存图像到磁盘，再离线求解（与 eyeinhand 相同流程）。"""
    from datetime import datetime

    print("=" * 55)
    print("  相机内参标定 (ChArUco)")
    print("=" * 55)

    camera = OrbbecCamera()
    try:
        camera.start()
    except Exception as e:
        print(f"[错误] 相机启动失败: {e}")
        return

    board_cfg = {
        "squares_x": args.squares_x,
        "squares_y": args.squares_y,
        "square_length": args.square_length,
        "marker_length": args.marker_length,
        "aruco_dict": args.aruco_dict,
        "legacy_pattern": False,
    }
    detector = BoardDetector("charuco", board_cfg)

    # 第 1 步：采集图像保存到磁盘
    img_dir = Path(args.output) / "intrinsics_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    count = len(list(img_dir.glob("*.png")))

    print(f"  手持标定板在相机前不同角度/距离移动（大角度倾斜！）")
    print(f"  按 [s] 保存图像, 按 [q] 求解并保存")
    print(f"  输出目录: {img_dir}\n")

    cv2.namedWindow("Camera Calib", cv2.WINDOW_NORMAL)
    while True:
        frame = camera.read_bgr()
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测 ChArUco 角点
        result = detector._charuco_detector.detectBoard(gray)
        if len(result) == 4:
            cc, ci, mc, mi = result
        else:
            cc, ci = result
            mc, mi = None, None

        vis = frame.copy()
        ready = cc is not None and ci is not None and len(cc) >= 6
        if mc is not None and mi is not None and len(mi) > 0:
            cv2.aruco.drawDetectedMarkers(vis, mc, mi)
        if ready:
            cv2.aruco.drawDetectedCornersCharuco(vis, cc, ci)

        n_c = len(cc) if cc is not None else 0
        n_m = len(mi) if mi is not None else 0
        cv2.putText(vis, f"markers={n_m} corners={n_c} saved={count}  [s]save [q]finish",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if ready:
            cv2.putText(vis, "READY", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Camera Calib", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s") and ready:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = img_dir / f"intr_{ts}.png"
            cv2.imwrite(str(path), frame)
            count += 1
            print(f"  已保存: {path.name}  ({n_c} 角点)")

    cv2.destroyAllWindows()
    camera.stop()

    # 第 2 步：从磁盘读图，检测 ChArUco 角点，标定
    image_paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))
    if len(image_paths) < 5:
        print(f"\n[取消] 仅 {len(image_paths)} 张图像，需要 >= 5")
        return

    print(f"\n  正在从 {len(image_paths)} 张图像标定...")

    all_corners = []
    all_ids = []
    img_size = None
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        result = detector._charuco_detector.detectBoard(gray)
        if len(result) == 4:
            cc, ci, _, _ = result
        else:
            cc, ci = result
        if cc is not None and ci is not None and len(cc) >= 6:
            all_corners.append(cc)
            all_ids.append(ci)
            img_size = (gray.shape[1], gray.shape[0])

    if len(all_corners) < 5:
        print(f"[取消] 仅 {len(all_corners)} 张有效 ChArUco 图像，需要 >= 5")
        return

    h, w = img_size or (480, 640)
    print(f"  有效图像: {len(all_corners)}, 分辨率: {w}x{h}")

    # 等价于 calibrateCameraCharuco（已在 4.11 移除）：
    # 用 matchImagePoints 获取 3D-2D 对应，再用 calibrateCamera
    all_obj_pts = []
    all_img_pts = []
    for corners, ids in zip(all_corners, all_ids):
        obj_pts, img_pts = detector.board.matchImagePoints(corners, ids)
        if obj_pts is not None and img_pts is not None and len(obj_pts) >= 6:
            all_obj_pts.append(obj_pts)
            all_img_pts.append(img_pts)

    init_mtx = np.array([
        [w * 1.2, 0, w / 2],
        [0, w * 1.2, h / 2],
        [0, 0, 1],
    ], dtype=np.float64)

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        all_obj_pts, all_img_pts, (w, h),
        cameraMatrix=init_mtx,
        distCoeffs=np.zeros(5),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS
             | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_FIX_PRINCIPAL_POINT,
    )

    if not ret:
        print("[错误] 标定失败")
        return

    # 重投影误差
    errs = []
    for i in range(len(all_obj_pts)):
        proj, _ = cv2.projectPoints(all_obj_pts[i], rvecs[i], tvecs[i], mtx, dist)
        proj = proj.reshape(-1, 2)
        img_pts = all_img_pts[i].reshape(-1, 2)
        errs.append(np.linalg.norm(img_pts - proj, axis=1).mean())
    mean_err = float(np.mean(errs))

    print(f"  重投影误差: {mean_err:.3f} px")
    print(f"  fx={mtx[0,0]:.2f}, fy={mtx[1,1]:.2f}")
    print(f"  cx={mtx[0,2]:.2f}, cy={mtx[1,2]:.2f}")

    if mean_err > 3.0:
        print(f"\n[警告] 重投影误差偏高 ({mean_err:.1f}px)")
        print(f"  建议：更多大角度斜拍，确保板子占画面 1/3~1/2")
        yn = input("  仍要保存吗？ [y/N] ").strip().lower()
        if yn != "y":
            print("  已放弃")
            return

    out = {
        "width": w, "height": h,
        "fx": float(mtx[0, 0]), "fy": float(mtx[1, 1]),
        "cx": float(mtx[0, 2]), "cy": float(mtx[1, 2]),
        "dist": dist.flatten().tolist(),
        "reprojection_error_px": mean_err,
        "num_frames": len(all_corners),
    }
    path = Path(args.output) / "intrinsics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  已保存: {path}")


def _verify_mode(args):
    """验证模式：加载已有标定结果，实时显示板子在基座系下的位置。"""
    from scipy.spatial.transform import Rotation as R

    result_path = Path(args.output) / "hand_eye_result.json"
    if not result_path.exists():
        print(f"[错误] 未找到标定结果: {result_path}")
        print("  请先运行标定后再验证。")
        return
    with open(result_path) as f:
        data = json.load(f)
    matrix = np.array(data["T_gripper_cam"]["matrix"])
    T_gripper_cam = matrix  # 4x4

    print("=" * 55)
    print("  标定验证模式")
    print("=" * 55)
    print(f"  已加载: {result_path}")
    print(f"  T_gripper_cam 平移: {data['T_gripper_cam']['translation_m']}")
    print()

    # 相机
    camera = OrbbecCamera()
    try:
        camera.start()
    except Exception as e:
        print(f"[错误] 相机启动失败: {e}")
        return
    cam_intr = camera.intrinsics
    cur_w, cur_h = cam_intr["width"], cam_intr["height"]
    intr_path = Path(args.output) / "intrinsics.json"
    if not args.raw_intrinsics and intr_path.exists():
        with open(intr_path) as f:
            calib = json.load(f)
        calib_w, calib_h = calib["width"], calib["height"]
        sx, sy = cur_w / calib_w, cur_h / calib_h
        camera_matrix = np.array([
            [calib["fx"] * sx, 0, calib["cx"] * sx],
            [0, calib["fy"] * sy, calib["cy"] * sy],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.array(calib.get("dist", [0,0,0,0,0]), dtype=np.float64)
        print(f"[相机] 加载标定内参 ({calib_w}x{calib_h}→{cur_w}x{cur_h})")
    else:
        camera_matrix = np.array([
            [cam_intr["fx"], 0, cam_intr["cx"]],
            [0, cam_intr["fy"], cam_intr["cy"]],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        print(f"[相机] 使用原生内参 ({cur_w}x{cur_h}, "
              f"fx={cam_intr['fx']:.1f}, fy={cam_intr['fy']:.1f})")

    # 标定板检测器
    board_cfg = {
        "squares_x": args.squares_x,
        "squares_y": args.squares_y,
        "square_length": args.square_length,
        "marker_length": args.marker_length,
        "aruco_dict": args.aruco_dict,
        "legacy_pattern": False,
    }
    detector = BoardDetector("charuco", board_cfg)

    # 机器人
    robot = None
    if not args.no_robot:
        try:
            robot = DobotClient(args.robot_ip)
            robot.connect()
            if not args.no_drag:
                robot.start_drag()
        except Exception as e:
            print(f"[警告] 机器人连接失败: {e}")

    print("  标定板保持不动，拖拽/移动机械臂到不同位姿")
    print("  面板上将分别显示短时抖动和跨位姿一致")
    print("  按 [r] 重置统计  按 [q] 退出\n")

    cv2.namedWindow("Verify", cv2.WINDOW_NORMAL)

    # ── 双窗口统计 ──
    # 短窗口：同一静止位姿下的检测抖动（~1.5 秒）
    short_history = []      # [(t_board, tcp)] 仅当前位姿
    short_n = 50
    # 长窗口：各静止位姿的均值汇总，评价跨位姿一致性
    pose_snapshots = []     # [{tcp, t_board, n_frames}]

    last_tcp = None
    tcp_delta = 5.0         # TCP 平移超过 5mm 视为切换位姿

    while True:
        frame = camera.read_bgr()
        if frame is None:
            continue

        rvec, tvec = detector.detect(frame, camera_matrix, dist_coeffs)
        t_cam = None
        tcp = None
        if rvec is not None:
            R_t2c, _ = cv2.Rodrigues(rvec)
            T_t2c = np.eye(4)
            T_t2c[:3, :3] = R_t2c
            T_t2c[:3, 3] = tvec.reshape(3)

            T_gripper2base = np.eye(4)
            if robot:
                pose = robot.get_pose_mm_deg()
                tcp = np.array(pose[:3])  # mm
                t_m = tcp / 1000.0
                rot = R.from_euler("xyz", pose[3:], degrees=True)
                T_gripper2base[:3, :3] = rot.as_matrix()
                T_gripper2base[:3, 3] = t_m

            T_cam2gripper = np.linalg.inv(T_gripper_cam)
            T_target2base = T_gripper2base @ T_cam2gripper @ T_t2c
            t_cam = T_target2base[:3, 3]  # meters

            # 检测机器人是否移到新位姿 → 自动归档并重置短窗口
            if tcp is not None and last_tcp is not None:
                dist = np.linalg.norm(tcp - last_tcp)
                if dist > tcp_delta and len(short_history) >= 10:
                    arr = np.array([h[0] for h in short_history])
                    pose_snapshots.append({
                        "tcp": last_tcp.copy(),
                        "t_board": arr.mean(axis=0),
                        "n_frames": len(short_history),
                    })
                    short_history.clear()

            if t_cam is not None:
                short_history.append((t_cam, tcp))
                if len(short_history) > short_n:
                    short_history.pop(0)

            if tcp is not None:
                last_tcp = tcp

        vis = detector.draw(frame,
                            rvec if rvec is not None else np.zeros((3, 1)),
                            tvec if tvec is not None else np.zeros((3, 1)))

        # ── 绘制统计面板 ──
        panel_h = 195
        cv2.rectangle(vis, (0, 0), (570, panel_h), (0, 0, 0), -1)

        y = 30

        # 当前值
        if t_cam is not None:
            x_mm, y_mm, z_mm = t_cam * 1000
            txt = f"Board: X={x_mm:+7.1f}  Y={y_mm:+7.1f}  Z={z_mm:+7.1f} mm"
            color = (0, 255, 0)
        else:
            txt = "Board: --"
            color = (0, 100, 255)
        cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += 28

        def std_color(v, lo=5, hi=15):
            if v < lo: return (0, 255, 0)
            if v < hi: return (0, 255, 255)
            return (0, 0, 255)

        # ── 短时抖动（当前位姿静止稳定性）──
        n_short = len(short_history)
        if n_short >= 10:
            arr = np.array([h[0] for h in short_history]) * 1000
            std_s = arr.std(axis=0)
            d = np.linalg.norm(arr - arr.mean(axis=0), axis=1)
            std3d_s = d.std()

            cv2.putText(vis, f"[短时抖动] N={n_short:3d}  (tp:{std3d_s:.1f}mm)", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            y += 24
            cv2.putText(vis, f"  Std X:{std_s[0]:5.1f}  Y:{std_s[1]:5.1f}  Z:{std_s[2]:5.1f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, std_color(std3d_s, 3, 8), 2)
        else:
            cv2.putText(vis, f"[短时抖动] collecting... ({n_short}/{10})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 100), 1)
        y += 30

        # ── 跨位姿一致性 ──
        n_poses = len(pose_snapshots)
        if n_poses >= 3:
            all_t = np.array([s["t_board"] for s in pose_snapshots]) * 1000
            mean_xyz = all_t.mean(axis=0)
            std_xyz = all_t.std(axis=0)
            d = np.linalg.norm(all_t - mean_xyz, axis=1)
            std3d_l = d.std()
            max_err = d.max()

            cv2.putText(vis, f"[跨位姿] poses={n_poses}  (tp:{std3d_l:.1f}mm max:{max_err:.1f}mm)",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            y += 24
            cv2.putText(vis, f"  Std X:{std_xyz[0]:5.1f}  Y:{std_xyz[1]:5.1f}  Z:{std_xyz[2]:5.1f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, std_color(std3d_l, 3, 8), 2)
            y += 24
            cv2.putText(vis, f"  Mean X:{mean_xyz[0]:+7.1f}  Y:{mean_xyz[1]:+7.1f}  Z:{mean_xyz[2]:+7.1f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y += 24

            # 各方法对比
            txt = ""
            for i, s in enumerate(pose_snapshots):
                txt += f"P{i}:{s['t_board'][0]*1000:+5.0f} "
            cv2.putText(vis, txt, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        else:
            cv2.putText(vis, f"[跨位姿] need {3-n_poses} more poses...", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 100), 1)

        cv2.imshow("Verify", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            short_history.clear()
            pose_snapshots.clear()
            print("  [统计] 已重置")

    cv2.destroyAllWindows()
    if robot:
        robot.close()
    camera.stop()
    print("[验证] 结束. 如果不同位姿下 'Board in base' 变化 < 2-3 cm，说明标定质量可接受。")


def _print_and_save(result, output_dir):
    """打印结果并保存"""
    m = result["metrics"]
    T_gc = result["T_gripper_cam"]

    print(f"\n  标定结果 (T_gripper_cam):")
    print(f"    平移: [{T_gc[0,3]:.4f}, {T_gc[1,3]:.4f}, {T_gc[2,3]:.4f}] m")
    print(f"    旋转矩阵 (3x3):")
    for row in T_gc[:3, :3]:
        print(f"      [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}]")
    print(f"\n  最佳方法: {result['best_method']}")
    print(f"  棋盘格位置标准差: {m['board_std_m']*1000:.2f} mm")
    print(f"  棋盘格位置均值误差: {m['board_mean_error_m']*1000:.2f} mm")
    print(f"  棋盘格位置最大误差: {m['board_max_error_m']*1000:.2f} mm")

    print(f"\n  各方法对比 (标定板位置标准差 mm):")
    for name, met in result["all_methods"].items():
        mark = " <-- best" if name == result["best_method"] else ""
        print(f"    {name:12s}: {met['board_std_m']*1000:.2f}{mark}")

    # 保存
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": "eye_in_hand",
        "num_samples": result["num_samples"],
        "best_method": result["best_method"],
        "metrics": m,
        "T_cam2gripper": {
            "matrix": result["T_cam2gripper"].tolist(),
            "translation_m": result["T_cam2gripper"][:3, 3].tolist(),
            "rotation_matrix": result["T_cam2gripper"][:3, :3].tolist(),
        },
        "T_gripper_cam": {
            "matrix": T_gc.tolist(),
            "translation_m": T_gc[:3, 3].tolist(),
            "rotation_matrix": T_gc[:3, :3].tolist(),
        },
        "all_methods": {
            n: {"board_std_m": m2["board_std_m"]}
            for n, m2 in result["all_methods"].items()
        },
    }
    with open(out_path / "hand_eye_result.json", "w") as f:
        json.dump(payload, f, indent=2)

    # 同时保存 T_gripper_cam 为单独的 .npy (给后续脚本使用)
    np.save(str(out_path / "hand_eye_transform.npy"), T_gc)

    print(f"\n  结果已保存:")
    print(f"    {out_path / 'hand_eye_result.json'}")
    print(f"    {out_path / 'hand_eye_transform.npy'}  (T_gripper_cam)")
    print(f"    {out_path / 'samples/'}  (标定样本)")


if __name__ == "__main__":
    main()
