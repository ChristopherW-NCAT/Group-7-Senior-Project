import argparse
import select
import sys
import termios
import time
import tty
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class WearableWalkDemo(Node):
    def __init__(self, speed: float = 0.35, turn_speed: float = 0.65):
        super().__init__('wearable_walk_demo')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.speed = speed
        self.turn_speed = turn_speed

    def send_vel(self, linear_x: float, angular_z: float):
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.pub.publish(msg)

    def run_auto_demo(self):
        """Walks the wearer along the sidewalk past obstacles, pauses at the curb, and resets."""
        self.get_logger().info('Auto-walk presentation demo started (Ctrl+C to stop).')
        segments = [
            (4.5, self.speed, 0.0, 'Walking toward trash clutter & low scaffolding crossbar'),
            (2.0, self.speed, -0.15, 'Veering slightly right past pedestrian & low tree branch'),
            (2.0, self.speed, 0.15, 'Re-aligning along sidewalk toward cross-street curb'),
            (4.0, self.speed, 0.0, 'Approaching cross-street curb drop-off'),
            (2.5, 0.0, 0.0, 'Stopped at curb drop-off'),
            (10.5, -self.speed * 1.1, 0.0, 'Resetting back to start of sidewalk'),
            (1.5, 0.0, 0.0, 'Ready for next loop'),
        ]
        try:
            while rclpy.ok():
                for dur, vx, wz, desc in segments:
                    self.get_logger().info(desc)
                    t_end = time.monotonic() + dur
                    while time.monotonic() < t_end and rclpy.ok():
                        self.send_vel(vx, wz)
                        time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.send_vel(0.0, 0.0)

    def run_keyboard_demo(self):
        """Hold-to-move WASD / arrow-key steering (auto-stops 0.35s after key release)."""
        print('\n=== NeuroLens Live Wearer Controls ===')
        print('  W / Up    : Walk forward')
        print('  S / Down  : Walk backward')
        print('  A / Left  : Turn left')
        print('  D / Right : Turn right')
        print('  Space     : Immediate stop')
        print('  Q         : Quit\n')

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        vx, wz = 0.0, 0.0
        last_key_time = 0.0
        try:
            tty.setraw(fd)
            while rclpy.ok():
                rlist, _, _ = select.select([sys.stdin], [], [], 0.08)
                if rlist:
                    last_key_time = time.monotonic()
                    ch = sys.stdin.read(1)
                    if ch == '\x1b':
                        seq = sys.stdin.read(2)
                        if seq == '[A':
                            ch = 'w'
                        elif seq == '[B':
                            ch = 's'
                        elif seq == '[D':
                            ch = 'a'
                        elif seq == '[C':
                            ch = 'd'
                    ch = ch.lower()
                    if ch == 'w':
                        vx, wz = self.speed, 0.0
                    elif ch == 's':
                        vx, wz = -self.speed, 0.0
                    elif ch == 'a':
                        vx, wz = 0.0, self.turn_speed
                    elif ch == 'd':
                        vx, wz = 0.0, -self.turn_speed
                    elif ch == ' ':
                        vx, wz = 0.0, 0.0
                    elif ch in ('q', '\x03'):
                        break
                if (vx != 0.0 or wz != 0.0) and (time.monotonic() - last_key_time > 0.35):
                    vx, wz = 0.0, 0.0
                self.send_vel(vx, wz)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            self.send_vel(0.0, 0.0)


def main():
    parser = argparse.ArgumentParser(description='Move the NeuroLens wearer in Gazebo.')
    parser.add_argument('--mode', choices=['auto', 'keyboard'], default='auto',
                        help='auto = scripted sidewalk loop; keyboard = hold-to-move WASD steering')
    parser.add_argument('--speed', type=float, default=0.35, help='Forward walk speed in m/s')
    args = parser.parse_args()

    rclpy.init()
    node = WearableWalkDemo(speed=args.speed)
    try:
        if args.mode == 'keyboard':
            node.run_keyboard_demo()
        else:
            node.run_auto_demo()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()