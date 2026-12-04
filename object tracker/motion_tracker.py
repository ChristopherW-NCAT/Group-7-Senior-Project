import math
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class MotionTrackerNode(Node):
    def __init__(self):
        super().__init__('motion_tracker_node')

        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'efficientdet_lite0.tflite')
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f'Missing MediaPipe model file: {model_path}. '
                'Place efficientdet_lite0.tflite in the object tracker/ folder.'
            )

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.ObjectDetectorOptions(
            base_options=base_options,
            score_threshold=0.35,
            max_results=8,
        )
        self.detector = vision.ObjectDetector.create_from_options(options)

        # Camera extrinsics matching simulation/worlds/demo_world.sdf
        self.cam_height_m = 1.40
        self.cam_pitch_rad = 0.436332
        self.cam_vfov_rad = 1.2217
        self.latest_depth = None

        self.haptic_state = {
            'FL': 0, 'FR': 0, 'LL': 0, 'LR': 0, 'HZ': 0, 'LMODE': 0,
            'HAZARD': 'CLEAR', 'LABEL': 'none', 'ZONE': 'Clear',
            'DIST': -1.0, 'HINT': 'Path clear', 'BBOX': (-1, -1, 0, 0),
        }

        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.on_image, 1
        )
        self.depth_sub = self.create_subscription(
            Image, '/camera/depth/image_raw', self.on_depth, 1
        )
        self.haptic_sub = self.create_subscription(
            String, '/neurolens/haptics', self.on_haptics, 10
        )
        self.detection_pub = self.create_publisher(
            String, '/neurolens/detections', 10
        )
        self.window_name = 'NeuroLens - Perception & Haptic HUD'
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(self.window_name, 640, 640)
        self.get_logger().info('Motion tracker listening on /camera/image_raw, /camera/depth/image_raw, /neurolens/haptics')

    def on_depth(self, msg: Image):
        if msg.encoding != '32FC1':
            return
        arr = np.frombuffer(msg.data, dtype=np.float32)
        if arr.size == msg.height * msg.width:
            self.latest_depth = arr.reshape((msg.height, msg.width)).copy()

    def on_haptics(self, msg: String):
        parsed = {}
        for part in msg.data.split('|'):
            if ':' in part:
                k, v = part.split(':', 1)
                parsed[k] = v

        try:
            self.haptic_state['FL'] = int(parsed.get('FL', 0))
            self.haptic_state['FR'] = int(parsed.get('FR', 0))
            self.haptic_state['LL'] = int(parsed.get('LL', 0))
            self.haptic_state['LR'] = int(parsed.get('LR', 0))
            self.haptic_state['HZ'] = int(parsed.get('HZ', 0))
            self.haptic_state['LMODE'] = int(parsed.get('LMODE', 0))
            self.haptic_state['HAZARD'] = parsed.get('HAZARD', 'CLEAR')
            self.haptic_state['LABEL'] = parsed.get('LABEL', 'none')
            self.haptic_state['ZONE'] = parsed.get('ZONE', 'Clear')
            self.haptic_state['DIST'] = float(parsed.get('DIST', -1.0))
            self.haptic_state['HINT'] = parsed.get('HINT', 'Path clear')
            bbox_vals = parsed.get('BBOX', '-1,-1,0,0').split(',')
            if len(bbox_vals) == 4:
                self.haptic_state['BBOX'] = tuple(int(v) for v in bbox_vals)
        except ValueError:
            pass

    def extract_depth_obstacles_and_curbs(self, frame_bgr):
        """Finds all physical obstacles (cars, trash cans, poles, branches) and curb drop-offs from 32FC1 depth."""
        if self.latest_depth is None:
            return []

        depth = self.latest_depth
        h, w = depth.shape
        valid = np.isfinite(depth) & (depth >= 0.35) & (depth <= 4.5)

        safe_depth = np.where(valid, depth, 0.0)
        fy = (h * 0.5) / math.tan(self.cam_vfov_rad * 0.5)
        ys = (np.arange(h, dtype=np.float32) - (h * 0.5)) / fy
        y_cam = safe_depth * ys[:, None]
        sin_p = math.sin(self.cam_pitch_rad)
        cos_p = math.cos(self.cam_pitch_rad)

        z_world = self.cam_height_m - (safe_depth * sin_p + y_cam * cos_p)
        x_fwd = safe_depth * cos_p - y_cam * sin_p
        in_range = valid & (x_fwd >= 0.4) & (x_fwd <= 4.2)

        # Highlight downward curb drop-offs (purple) and close upward steps/stairs <= 1.8m (cyan)
        curb_mask = valid & (x_fwd >= 0.4) & (x_fwd <= 1.65) & (z_world <= -0.10) & (z_world >= -0.80)
        upper_mask = valid & (z_world > 0.45) & (z_world <= 1.98)
        col_upper_min = np.min(np.where(upper_mask, x_fwd, 99.0), axis=0)
        step_mask = (valid & (x_fwd >= 0.4) & (x_fwd <= 1.65) & (z_world >= 0.08) & (z_world <= 0.38) &
                     (col_upper_min[None, :] > x_fwd + 0.35))
        if np.count_nonzero(curb_mask) > 120 or np.count_nonzero(step_mask) > 120:
            overlay = frame_bgr.copy()
            overlay[curb_mask] = (210, 90, 140)
            overlay[step_mask] = (230, 210, 40)
            cv2.addWeighted(overlay, 0.35, frame_bgr, 0.65, 0, frame_bgr)

        # Segment solid physical obstacles (0.15m <= z_world <= 1.75m) into bounding boxes
        obs_mask = (in_range & (z_world >= 0.15) & (z_world <= 1.75)).astype(np.uint8) * 255
        kernel = np.ones((7, 7), np.uint8)
        obs_mask = cv2.morphologyEx(obs_mask, cv2.MORPH_OPEN, kernel)
        obs_mask = cv2.morphologyEx(obs_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(obs_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        depth_boxes = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 900:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            roi_d = x_fwd[by:by + bh, bx:bx + bw]
            roi_m = obs_mask[by:by + bh, bx:bx + bw] > 0
            pts = roi_d[roi_m]
            if pts.size < 20:
                continue
            dist_m = float(np.percentile(pts, 20))
            depth_boxes.append((bx, by, bw, bh, dist_m))
        return depth_boxes

    @staticmethod
    def boxes_overlap(box_a, box_b):
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        ix0, iy0 = max(ax, bx), max(ay, by)
        ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        inter = (ix1 - ix0) * (iy1 - iy0)
        min_area = min(aw * ah, bw * bh)
        return min_area > 0 and (inter / min_area) > 0.45

    def draw_directional_hud(self, frame_bgr):
        h, w, _ = frame_bgr.shape
        third = w // 3

        cv2.line(frame_bgr, (third, 42), (third, h - 100), (180, 180, 180), 1)
        cv2.line(frame_bgr, (2 * third, 42), (2 * third, h - 100), (180, 180, 180), 1)

        hazard = self.haptic_state['HAZARD']
        hint = self.haptic_state['HINT']
        dist = self.haptic_state['DIST']
        banner_color = (35, 130, 50)
        if hazard in ('CURB_DROP', 'OVERHEAD') or self.haptic_state['HZ'] == -1:
            banner_color = (30, 30, 210)
        elif hazard != 'CLEAR':
            banner_color = (20, 135, 220)

        cv2.rectangle(frame_bgr, (0, 0), (w, 40), banner_color, -1)
        dist_str = f' ({dist:.1f}m)' if dist > 0 else ''
        banner_text = f'[{hazard}] {hint}{dist_str}'
        cv2.putText(
            frame_bgr, banner_text, (12, 27),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2
        )

        panel_top = h - 95
        cv2.rectangle(frame_bgr, (0, panel_top), (w, h), (22, 24, 30), -1)

        hz = self.haptic_state['HZ']
        lmode = self.haptic_state['LMODE']
        upper_pulse_on = True if hz <= 0 else (int(time.monotonic() * hz * 2) % 2 == 0)
        lower_pulse_on = True if lmode != 2 else (int(time.monotonic() * 10) % 2 == 0)

        channels = [
            ('FL (L-Shldr)', self.haptic_state['FL'], upper_pulse_on, False),
            ('FR (R-Shldr)', self.haptic_state['FR'], upper_pulse_on, False),
            ('LL (L-Hip)', self.haptic_state['LL'], lower_pulse_on, True),
            ('LR (R-Hip)', self.haptic_state['LR'], lower_pulse_on, True),
        ]
        col_w = w // 4
        for idx, (name, pwm, is_on, is_lower) in enumerate(channels):
            x0 = idx * col_w + 10
            bar_w = col_w - 20
            cv2.putText(
                frame_bgr, f'{name}: {pwm}%', (x0, panel_top + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1
            )
            cv2.rectangle(frame_bgr, (x0, panel_top + 36), (x0 + bar_w, panel_top + 60), (60, 65, 75), -1)
            fill_w = int(bar_w * (pwm / 100.0))
            if fill_w > 0 and is_on:
                if is_lower and lmode == 4:
                    bar_color = (230, 210, 40)  # Cyan for upward step/stairs
                elif is_lower and lmode == 1:
                    bar_color = (210, 100, 180)  # Gentle purple hum for curb awareness
                elif pwm >= 90:
                    bar_color = (30, 40, 235)
                elif pwm >= 60:
                    bar_color = (20, 165, 245)
                else:
                    bar_color = (60, 200, 110)
                cv2.rectangle(frame_bgr, (x0, panel_top + 36), (x0 + fill_w, panel_top + 60), bar_color, -1)

        shldr_str = 'CONT' if hz == -1 else (f'{hz}Hz PULSE' if hz > 0 else 'IDLE')
        hip_str = 'LOW HUM (CURB)' if lmode == 1 else ('5Hz CURB' if lmode == 2 else ('CONT CURB' if lmode == 3 else ('STEP UP' if lmode == 4 else ('LOW BARRIER' if lmode == 5 else 'IDLE'))))
        cv2.putText(
            frame_bgr, f'Vest: Shoulders={shldr_str} | Hips={hip_str}', (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 210, 235), 1
        )

    def on_image(self, msg: Image):
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))[:, :, :3]
        if msg.encoding in ('bgr8', 'bgra8'):
            image_rgb = np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
            frame_bgr = np.ascontiguousarray(raw.copy())
        else:
            image_rgb = np.ascontiguousarray(raw.copy())
            frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        h, w, _ = frame_bgr.shape
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        detection_result = self.detector.detect(mp_image)

        batch_packets = []
        semantic_boxes = []
        primary_bbox = self.haptic_state['BBOX']

        # 1. Semantic detections from MediaPipe (people, cars, stop signs, etc.)
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            start_x, start_y = bbox.origin_x, bbox.origin_y
            bw, bh = bbox.width, bbox.height
            semantic_boxes.append((start_x, start_y, bw, bh))

            category = detection.categories[0]
            label_name = category.category_name
            score = round(category.score * 100, 1)
            batch_packets.append(f'{label_name}|{start_x}|{start_y}|{bw}|{bh}|{score}')

            is_primary = primary_bbox[2] > 0 and self.boxes_overlap((start_x, start_y, bw, bh), primary_bbox)
            box_color = (0, 0, 255) if is_primary else (0, 220, 0)
            tag = ' [PRIMARY RISK]' if is_primary else ''
            cv2.rectangle(frame_bgr, (start_x, start_y), (start_x + bw, start_y + bh), box_color, 3 if is_primary else 2)
            y_text = start_y - 10 if start_y - 10 > 50 else start_y + 20
            cv2.putText(
                frame_bgr, f'{label_name} {score}%{tag}', (start_x, y_text),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2
            )

        # 2. All-obstacle depth detections (catches unlabeled cars, trash cans, poles, trees, walls)
        depth_boxes = self.extract_depth_obstacles_and_curbs(frame_bgr)
        for bx, by, bw, bh, dist_m in depth_boxes:
            if any(self.boxes_overlap((bx, by, bw, bh), sb) for sb in semantic_boxes):
                continue
            batch_packets.append(f'obstacle|{bx}|{by}|{bw}|{bh}|95.0|{dist_m:.2f}')

            is_primary = primary_bbox[2] > 0 and self.boxes_overlap((bx, by, bw, bh), primary_bbox)
            box_color = (0, 0, 255) if is_primary else (235, 200, 40)
            tag = ' [PRIMARY RISK]' if is_primary else ''
            cv2.rectangle(frame_bgr, (bx, by), (bx + bw, by + bh), box_color, 3 if is_primary else 2)
            y_text = by - 8 if by - 8 > 50 else by + 20
            cv2.putText(
                frame_bgr, f'obstacle {dist_m:.1f}m{tag}', (bx, y_text),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2
            )

        packet_msg = String()
        packet_msg.data = ';'.join(batch_packets)
        self.detection_pub.publish(packet_msg)

        self.draw_directional_hud(frame_bgr)
        cv2.imshow(self.window_name, frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = MotionTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()