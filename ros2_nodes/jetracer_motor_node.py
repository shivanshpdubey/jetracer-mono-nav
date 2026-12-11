#!/usr/bin/env python3
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import Adafruit_PureIO.smbus as smbus
from Adafruit_MotorHAT.Adafruit_PWM_Servo_Driver import PWM


class JetRacerMotorNode(Node):
    def __init__(self):
        super().__init__('jetracer_motors')

        self.declare_parameter('steering_gain', -0.65)
        self.declare_parameter('steering_offset', 0.0)
        self.declare_parameter('throttle_gain', 0.8)
        self.declare_parameter('right_trim_pwm', 320)
        self.declare_parameter('left_trim_pwm', 0)
        self.declare_parameter('max_slew_per_tick', 0.09)
        self.declare_parameter('v_throttle_guard', 9.50)
        self.declare_parameter('cmd_timeout_s', 0.6)

        self.steering_gain = float(self.get_parameter('steering_gain').value)
        self.steering_offset = float(self.get_parameter('steering_offset').value)
        self.throttle_gain = float(self.get_parameter('throttle_gain').value)
        self.right_trim_pwm = int(self.get_parameter('right_trim_pwm').value)
        self.left_trim_pwm = int(self.get_parameter('left_trim_pwm').value)
        self.max_slew = float(self.get_parameter('max_slew_per_tick').value)
        self.v_guard = float(self.get_parameter('v_throttle_guard').value)
        self.cmd_timeout = float(self.get_parameter('cmd_timeout_s').value)

        self.pwm_steer = PWM(0x40, debug=False, i2c_bus=1)
        self.pwm_steer.setPWMFreq(50)
        self.pwm_motor = PWM(0x60, debug=False, i2c_bus=1)
        self.pwm_motor.setPWMFreq(1600)

        try:
            self.i2c_bus = smbus.SMBus(1)
        except Exception:
            self.i2c_bus = None

        self.target_speed = 0.0
        self.target_steer = 0.0
        self.actual_speed = 0.0
        self.last_cmd_t = time.time()
        self.v_bus = 12.0
        self.tick = 0

        self._apply_steering(0.0)
        self._apply_throttle(0.0)

        self.sub = self.create_subscription(Twist, '/jetbot/cmd_vel', self.cmd_callback, 10)
        self.timer = self.create_timer(0.05, self.slew_loop)  # 20 Hz slew-rate governor
        self.get_logger().info(
            f"JetRacer motor+INA219 governor ready (right_trim=+{self.right_trim_pwm}, slew={self.max_slew}/50ms)"
        )

    def _read_v_bus(self):
        if self.i2c_bus is None:
            return self.v_bus
        try:
            raw = self.i2c_bus.read_word_data(0x41, 0x02)
            swapped = ((raw & 0xFF) << 8) | (raw >> 8)
            self.v_bus = (swapped >> 3) * 0.004
        except Exception:
            pass
        return self.v_bus

    def _apply_steering(self, steer):
        steer = max(-1.0, min(1.0, float(steer)))
        val = max(-1.0, min(1.0, steer * self.steering_gain + self.steering_offset))
        duty_16 = int(2458 + ((val + 1.0) / 2.0) * 4918)
        self.pwm_steer.setPWM(0, 0, duty_16 >> 4)

    def _apply_throttle(self, throttle):
        throttle = max(-1.0, min(1.0, float(throttle)))
        if abs(throttle) < 1e-3:
            for ch in range(8):
                self.pwm_motor.setPWM(ch, 0, 0)
            return

        base_duty = int(4095 * min(1.0, abs(throttle) * self.throttle_gain))
        duty_right = min(4095, base_duty + self.right_trim_pwm)
        duty_left = min(4095, base_duty + self.left_trim_pwm)

        if throttle > 0:  # Reverse
            self.pwm_motor.setPWM(0, 0, duty_right)
            self.pwm_motor.setPWM(1, 0, 4095)
            self.pwm_motor.setPWM(2, 0, 0)
            self.pwm_motor.setPWM(3, 0, 0)
            self.pwm_motor.setPWM(4, 0, duty_right)
            self.pwm_motor.setPWM(7, 0, duty_left)
            self.pwm_motor.setPWM(6, 0, 4095)
            self.pwm_motor.setPWM(5, 0, 0)
        else:             # Forward
            self.pwm_motor.setPWM(0, 0, duty_right)
            self.pwm_motor.setPWM(1, 0, 0)
            self.pwm_motor.setPWM(2, 0, 4095)
            self.pwm_motor.setPWM(3, 0, duty_right)
            self.pwm_motor.setPWM(4, 0, 0)
            self.pwm_motor.setPWM(7, 0, duty_left)
            self.pwm_motor.setPWM(6, 0, 0)
            self.pwm_motor.setPWM(5, 0, 4095)

    def cmd_callback(self, msg):
        self.target_speed = max(-1.0, min(1.0, float(msg.linear.x)))
        self.target_steer = max(-1.0, min(1.0, float(msg.angular.z)))
        self.last_cmd_t = time.time()

    def slew_loop(self):
        self.tick += 1
        v_bus = self._read_v_bus()

        # Safety watchdog if publisher stopped
        if (time.time() - self.last_cmd_t) > self.cmd_timeout:
            self.target_speed = 0.0
            self.target_steer = 0.0

        # Immediate stop when zero speed commanded; slew-limit accelerations
        if abs(self.target_speed) < 1e-3:
            self.actual_speed = 0.0
        else:
            step = self.max_slew
            tgt = self.target_speed
            if v_bus < self.v_guard:
                step *= 0.5
                tgt = max(-0.36, min(0.38, tgt))
            dv = tgt - self.actual_speed
            if abs(dv) > step:
                self.actual_speed += step * (1.0 if dv > 0 else -1.0)
            else:
                self.actual_speed = tgt

        self._apply_steering(self.target_steer)
        self._apply_throttle( -self.actual_speed )

        if self.tick % 300 == 0 and v_bus < self.v_guard:
            self.get_logger().warn(f"Low voltage guard active: V_bus={v_bus:.2f}V")


def main(args=None):
    rclpy.init(args=args)
    node = JetRacerMotorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._apply_throttle(0.0)
        node._apply_steering(0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
