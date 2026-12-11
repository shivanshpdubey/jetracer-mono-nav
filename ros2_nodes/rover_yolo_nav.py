#!/usr/bin/env python3
import csv
import math
import time
import threading
import cv2
import torch
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox


def bbox_iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


class RoverNovelNavigator(Node):
    def __init__(self):
        super().__init__('rover_yolo_nav')
        self.cmd_pub = self.create_publisher(Twist, '/jetbot/cmd_vel', 10)

        self.class_names = {0: 'person', 39: 'bottle', 56: 'chair', 57: 'couch', 60: 'table'}
        self.obs_radii = {0: 0.25, 56: 0.26, 57: 0.45, 60: 0.40, 39: 0.08}

        # Parameters
        self.declare_parameter('weights', 'yolov5n.engine')
        self.declare_parameter('imgsz', 320)
        self.declare_parameter('target_class', 39)
        self.declare_parameter('conf_thres', 0.22)
        self.declare_parameter('cam_height', 0.105)
        self.declare_parameter('cam_pitch', 16.5)
        self.declare_parameter('front_overhang', 0.06)
        self.declare_parameter('wheelbase', 0.145)
        self.declare_parameter('r_min', 0.55)
        self.declare_parameter('rover_half_width', 0.085)
        self.declare_parameter('stop_dist_m', 0.35)
        self.declare_parameter('cruise_speed', 0.45)
        self.declare_parameter('min_roll_speed', 0.36)
        self.declare_parameter('reverse_speed', -0.34)
        self.declare_parameter('hold_sec', 1.2)
        self.declare_parameter('dry_run', False)

        weights = self.get_parameter('weights').value
        sz = int(self.get_parameter('imgsz').value)
        self.imgsz = (sz, sz)
        self.target_id = int(self.get_parameter('target_class').value)
        self.conf_thres = float(self.get_parameter('conf_thres').value)
        self.h_cam = float(self.get_parameter('cam_height').value)
        self.th_pitch = math.radians(float(self.get_parameter('cam_pitch').value))
        self.d_front = float(self.get_parameter('front_overhang').value)
        self.wheelbase = float(self.get_parameter('wheelbase').value)
        self.r_min = float(self.get_parameter('r_min').value)
        self.half_w = float(self.get_parameter('rover_half_width').value)
        self.stop_dist = float(self.get_parameter('stop_dist_m').value)
        self.cruise_speed = float(self.get_parameter('cruise_speed').value)
        self.min_roll_speed = float(self.get_parameter('min_roll_speed').value)
        self.reverse_speed = float(self.get_parameter('reverse_speed').value)
        self.hold_sec = float(self.get_parameter('hold_sec').value)
        self.dry_run = bool(self.get_parameter('dry_run').value)

        self.alpha_max = math.atan2(self.wheelbase, self.r_min)
        self.target_set = {39, 56} if self.target_id == -1 else {self.target_id}
        self.detect_classes = sorted(self.target_set | {0, 56, 57, 60})

        # Load calibrated fisheye intrinsics (1640x1232)
        calib = np.load('/workspace/yolov5/camera_calib_fisheye.npz')
        self.K, self.D = calib['K'], calib['D']

        self.get_logger().info(f"Loading {weights} @ {sz}x{sz} (pitch={math.degrees(self.th_pitch):.1f}deg, stop_dist={self.stop_dist:.2f}m)")
        self.device = torch.device('cuda:0')
        self.model = DetectMultiBackend(weights, device=self.device, fp16=True)
        self.model.warmup(imgsz=(1, 3, *self.imgsz))

        # Sensor Mode 3: Full 1640x1232 FOV @ 30fps
        gst_pipeline = (
            "nvarguscamerasrc sensor-id=0 ! "
            "video/x-raw(memory:NVMM), width=1640, height=1232, format=NV12, framerate=30/1 ! "
            "nvvidconv ! video/x-raw, width=640, height=480, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! "
            "appsink max-buffers=1 drop=true sync=false"
        )
        self.cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            self.get_logger().error("Could not open CSI camera!")
            return

        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.running = True
        self.cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.cam_thread.start()

        # State machine & tracking memory
        self.state = "APPROACH"
        self.state_timer = 0.0
        self.kturn_steer = 0.0
        self.prev_steer = 0.0
        self.prev_speed = 0.0
        self.locked_bbox = None
        self.last_target_xy = None
        self.last_seen_t = 0.0
        self.last_obs_x = 9.9
        self.kturn_cooldown_until = 0.0
        self.at_goal = False
        self.next_yolo_t = 0.0
        self.current_hz = 12.0
        self.cached_targets = []
        self.cached_obstacles = []
        self.last_tick_t = time.time()
        self.tick = 0

        self.csv_file = open('/workspace/yolov5/nav_telemetry.csv', 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(['t', 'state', 'X_t', 'Y_t', 'conf', 'n_obs', 'spd', 'steer', 'hz', 'infer_ms'])

        self.get_logger().info(f"Novel Navigator Ready! dry_run={self.dry_run}")
        self.timer = self.create_timer(0.08, self.control_loop)  # up to ~12.5 Hz

    def _camera_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                with self.frame_lock:
                    self.latest_frame = frame

    def pixel_to_ego_floor(self, u_640, v_480):
        """Contribution 1: Sparse point-only fisheye undistort -> metric ego (X_fwd, Y_left) in m."""
        u = u_640 * (1640.0 / 640.0)
        v = v_480 * (1232.0 / 480.0)
        xn, yn = cv2.fisheye.undistortPoints(np.array([[[u, v]]], np.float64), self.K, self.D)[0, 0]
        right = np.array([0.0, 1.0, 0.0])
        down = np.array([-math.sin(self.th_pitch), 0.0, -math.cos(self.th_pitch)])
        axis = np.array([math.cos(self.th_pitch), 0.0, -math.sin(self.th_pitch)])
        ray = xn * right + yn * down + axis
        if ray[2] >= -1e-3:
            return None
        t = self.h_cam / -ray[2]
        X_fwd = float(t * ray[0] - self.d_front)
        Y_left = float(-t * ray[1])
        if X_fwd < -0.15 or X_fwd > 5.0:
            return None
        return X_fwd, Y_left

    def _predict_ego_target(self, dt):
        if self.last_target_xy is None or self.dry_run:
            return None
        tx, ty = self.last_target_xy
        dpsi = (self.prev_speed / self.wheelbase) * math.tan(self.prev_steer * self.alpha_max) * dt
        tx_s = tx - self.prev_speed * dt
        c, s = math.cos(-dpsi), math.sin(-dpsi)
        return tx_s * c - ty * s, tx_s * s + ty * c

    def _is_unreachable_crescent(self, X_t, Y_t):
        bearing = abs(math.degrees(math.atan2(Y_t, max(0.01, X_t))))
        if bearing < 32.0:
            return False
        return math.hypot(X_t, abs(Y_t) - self.r_min) < (self.r_min * 0.96)

    def _select_target(self, candidates, pred_xy):
        if not candidates:
            return None
        if self.locked_bbox is not None or pred_xy is not None:
            scored = []
            for item in candidates:
                bbox, X, Y, conf, cls = item
                iou = bbox_iou(bbox, self.locked_bbox) if self.locked_bbox is not None else 0.0
                d_pred = math.hypot(X - pred_xy[0], Y - pred_xy[1]) if pred_xy is not None else 9.9
                scored.append((iou, d_pred, conf, item))
            best_iou = max(scored, key=lambda t: (t[0], t[2]))
            if best_iou[0] >= 0.15:
                return best_iou[3]
            best_pos = min(scored, key=lambda t: t[1])
            if pred_xy is not None and best_pos[1] <= 0.75:
                return best_pos[3]
            return None
        return min(candidates, key=lambda item: math.hypot(item[1], item[2]) + 1.5 * abs(item[2]))

    def _rollout_arc(self, X_t, Y_t, obstacles):
        dist_t = math.hypot(X_t, Y_t)
        obs_look = min(1.45, max(0.35, dist_t))
        eval_look = min(0.85, max(0.25, dist_t))
        deltas = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        best_d, best_cost, found_safe = 0.0, float('inf'), False

        for d in deltas:
            kappa = math.tan(d * self.alpha_max) / self.wheelbase
            collides, min_clr = False, 2.0
            xc, yc, psi = 0.0, 0.0, 0.0
            xe, ye, pe = 0.0, 0.0, 0.0
            n_steps = 12
            ds = obs_look / n_steps
            for i in range(n_steps):
                psi += kappa * ds
                xc += ds * math.cos(psi)
                yc += ds * math.sin(psi)
                if (i + 1) * ds <= eval_look + 1e-6:
                    xe, ye, pe = xc, yc, psi
                for ox, oy, orad in obstacles:
                    if ox <= 0.0 or ox > (X_t + 0.05):
                        continue
                    clr = math.hypot(xc - ox, yc - oy) - (orad + self.half_w)
                    min_clr = min(min_clr, clr)
                    if clr < 0.0:
                        collides = True
                        break
                if collides:
                    break
            if collides:
                continue
            found_safe = True
            end_dist = math.hypot(X_t - xe, Y_t - ye)
            heading_err = abs(math.atan2(Y_t, max(0.05, X_t)) - pe)
            fov_pen = abs(math.atan2(Y_t - ye, max(0.05, X_t - xe)) - pe)
            obs_pen = (0.25 / max(0.04, min_clr)) if obstacles else 0.0
            smooth_pen = abs(d - self.prev_steer)
            cost = 2.0 * end_dist + 0.55 * heading_err + 0.35 * fov_pen + obs_pen + 0.12 * smooth_pen
            if cost < best_cost:
                best_cost, best_d = cost, d
        return best_d, found_safe

    def control_loop(self):
        now = time.time()
        dt = max(0.02, min(0.25, now - self.last_tick_t))
        self.last_tick_t = now
        self.tick += 1

        with self.frame_lock:
            if self.latest_frame is None:
                return
            frame = self.latest_frame.copy()

        infer_ms = 0.0
        if now >= self.next_yolo_t:
            t0 = time.time()
            self.next_yolo_t = now + (1.0 / self.current_hz)
            img = letterbox(frame, self.imgsz, stride=32, auto=False)[0]
            im_t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).to(self.device)
            im_t = (im_t.half() if self.model.fp16 else im_t.float()) / 255.0
            with torch.no_grad():
                pred = self.model(im_t[None])
            if isinstance(pred, (list, tuple)):
                pred = [p for p in pred if torch.is_tensor(p) and p.ndim == 3][0]
            det = non_max_suppression(pred, conf_thres=self.conf_thres, iou_thres=0.45, classes=self.detect_classes)[0]
            infer_ms = (time.time() - t0) * 1000.0

            self.cached_targets = []
            self.cached_obstacles = []
            if len(det):
                det[:, :4] = scale_boxes(im_t.shape[1:], det[:, :4], frame.shape).round()
                for x1, y1, x2, y2, conf, cls in det.cpu().numpy():
                    c_id = int(cls)
                    ego = self.pixel_to_ego_floor(0.5 * (x1 + x2), y2)
                    if ego is None:
                        continue
                    xp, yp = ego
                    if c_id in self.target_set:
                        self.cached_targets.append(((float(x1), float(y1), float(x2), float(y2)), xp, yp, float(conf), c_id))
                    else:
                        self.cached_obstacles.append((xp, yp, self.obs_radii.get(c_id, 0.28)))

        pred_xy = self._predict_ego_target(dt)
        chosen = self._select_target(self.cached_targets, pred_xy)

        cmd_v, cmd_s = 0.0, 0.0
        conf_log, tx_log, ty_log = 0.0, float('nan'), float('nan')

        if self.state == "K_TURN_REVERSE":
            self.state_timer -= dt
            if chosen is not None:
                bbox, Xt, Yt, conf, _ = chosen
                self.locked_bbox, self.last_target_xy, self.last_seen_t, self.last_obs_x = bbox, (Xt, Yt), now, Xt
                tx_log, ty_log, conf_log = Xt, Yt, conf
                if not self._is_unreachable_crescent(Xt, Yt) and abs(math.degrees(math.atan2(Yt, max(0.05, Xt)))) < 25.0:
                    self.state, self.state_timer = "STOP_SETTLE", 0.15
            elif pred_xy is not None:
                self.last_target_xy = pred_xy
            if self.state == "K_TURN_REVERSE":
                if self.state_timer <= 0.0:
                    self.state, self.state_timer = "STOP_SETTLE", 0.15
                else:
                    cmd_v, cmd_s = self.reverse_speed, self.kturn_steer

        elif self.state == "STOP_SETTLE":
            self.state_timer -= dt
            if pred_xy is not None:
                self.last_target_xy = pred_xy
            if self.state_timer <= 0.0:
                self.state = "APPROACH"
                self.kturn_cooldown_until = now + 2.5

        elif chosen is not None:
            bbox, Xt, Yt, conf, c_id = chosen
            self.locked_bbox, self.last_target_xy, self.last_seen_t, self.last_obs_x = bbox, (Xt, Yt), now, Xt
            tx_log, ty_log, conf_log = Xt, Yt, conf
            dist = math.hypot(Xt, Yt)

            if Xt <= self.stop_dist and abs(Yt) <= 0.25:
                self.at_goal = True
                self.state = "GOAL_STOP"
                cmd_v, cmd_s = 0.0, 0.0
            else:
                self.at_goal = False
                if now >= self.kturn_cooldown_until and self._is_unreachable_crescent(Xt, Yt):
                    self.state = "K_TURN_REVERSE"
                    self.state_timer = 0.85
                    self.kturn_steer = -0.80 if Yt > 0.0 else 0.80
                    cmd_v, cmd_s = self.reverse_speed, self.kturn_steer
                else:
                    steer, safe = self._rollout_arc(Xt, Yt, self.cached_obstacles)
                    if not safe and now >= self.kturn_cooldown_until:
                        self.state, self.state_timer, self.kturn_steer = "K_TURN_REVERSE", 0.65, 0.0
                        cmd_v, cmd_s = self.reverse_speed, 0.0
                    else:
                        self.state = "TERMINAL_LOCK" if dist < 1.2 else "APPROACH"
                        cmd_s = steer
                        cmd_v = self.min_roll_speed if dist < 0.75 else self.cruise_speed

        else:
            dt_lost = now - self.last_seen_t
            if pred_xy is not None:
                self.last_target_xy = pred_xy
            # Close-range safety: never coast forward if target was already inside 0.50m
            if self.last_obs_x < 0.45 and dt_lost <= 1.5:
                self.state = "GOAL_STOP" if self.at_goal else "LOST_STOP"
            elif self.last_target_xy is not None and dt_lost <= self.hold_sec and not self.at_goal:
                self.state = "COAST_HOLD"
                steer, safe = self._rollout_arc(self.last_target_xy[0], self.last_target_xy[1], self.cached_obstacles)
                cmd_s = steer if safe else self.prev_steer * 0.6
                cmd_v = self.min_roll_speed
            else:
                self.state = "LOST_STOP"
                if dt_lost > self.hold_sec + 0.3:
                    self.locked_bbox = None
                    self.last_target_xy = None
                    self.last_obs_x = 9.9
                    self.at_goal = False

        # Adaptive inference scheduler (4 Hz straight cruise <-> 12 Hz turns/obstacles/close)
        if self.last_target_xy is None or self.state in ("K_TURN_REVERSE", "TERMINAL_LOCK", "COAST_HOLD"):
            self.current_hz = 12.0
        elif abs(cmd_s) > 0.35 or self.last_target_xy[0] < 1.6 or any(ox < 1.5 for ox, _, _ in self.cached_obstacles):
            self.current_hz = 12.0
        else:
            self.current_hz = 4.0

        self.prev_speed, self.prev_steer = cmd_v, cmd_s
        self.csv_writer.writerow([
            round(now, 3), self.state,
            None if math.isnan(tx_log) else round(tx_log, 3),
            None if math.isnan(ty_log) else round(ty_log, 3),
            round(conf_log, 2), len(self.cached_obstacles),
            round(cmd_v, 2), round(cmd_s, 2), self.current_hz, round(infer_ms, 1)
        ])

        if self.tick % 4 == 0:
            pos_str = f"X={tx_log:.2f}m Y={ty_log:+.2f}m" if not math.isnan(tx_log) else "no-target"
            self.get_logger().info(
                f"[{self.state}] {pos_str} obs={len(self.cached_obstacles)} -> v={cmd_v:+.2f} str={cmd_s:+.2f} ({self.current_hz:.0f}Hz)"
            )

        twist = Twist()
        if not self.dry_run:
            twist.linear.x = float(cmd_v)
            twist.angular.z = float(cmd_s)
        self.cmd_pub.publish(twist)

    def stop_robot(self):
        self.running = False
        self.cmd_pub.publish(Twist())
        try:
            self.csv_file.close()
        except Exception:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = RoverNovelNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        if hasattr(node, 'cap') and node.cap:
            node.cap.release()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
