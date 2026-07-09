#!/usr/bin/env python3
import os
import sys
import time

# Allow this script to import hardware drivers from Code/Server.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "Server"))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

from motor import Ordinary_Car
from servo import Servo
from ultrasonic import Ultrasonic


STOP_DISTANCE_CM = 30.0
FORWARD_SPEED = 450
TURN_SPEED = 550
TURN_DURATION_SEC = 0.5
SERVO_SETTLE_SEC = 0.2
LOOP_DELAY_SEC = 0.05

LEFT_ANGLE = 30
FRONT_ANGLE = 90
RIGHT_ANGLE = 150
SERVO_CHANNEL = "0"


class ObstacleAvoidanceCar:
    def __init__(self):
        self.motor = Ordinary_Car()
        self.servo = Servo()
        self.ultrasonic = Ultrasonic()
        self.servo.set_servo_pwm(SERVO_CHANNEL, FRONT_ANGLE)
        time.sleep(SERVO_SETTLE_SEC)

    def drive_forward(self):
        self.motor.set_motor_model(FORWARD_SPEED, FORWARD_SPEED, FORWARD_SPEED, FORWARD_SPEED)

    def stop(self):
        self.motor.set_motor_model(0, 0, 0, 0)

    def turn_left(self):
        self.motor.set_motor_model(-TURN_SPEED, -TURN_SPEED, TURN_SPEED, TURN_SPEED)

    def turn_right(self):
        self.motor.set_motor_model(TURN_SPEED, TURN_SPEED, -TURN_SPEED, -TURN_SPEED)

    def measure_at(self, angle):
        self.servo.set_servo_pwm(SERVO_CHANNEL, angle)
        time.sleep(SERVO_SETTLE_SEC)
        distance = self.ultrasonic.get_distance()
        if distance is None:
            return 0.0
        return float(distance)

    def scan_distances(self):
        left = self.measure_at(LEFT_ANGLE)
        front = self.measure_at(FRONT_ANGLE)
        right = self.measure_at(RIGHT_ANGLE)
        self.servo.set_servo_pwm(SERVO_CHANNEL, FRONT_ANGLE)
        return left, front, right

    def run(self):
        try:
            while True:
                front_distance = self.ultrasonic.get_distance()
                if front_distance is None:
                    front_distance = 0.0

                if front_distance > STOP_DISTANCE_CM:
                    self.drive_forward()
                    time.sleep(LOOP_DELAY_SEC)
                    continue

                self.stop()
                left, front, right = self.scan_distances()
                print(
                    "Left={:.1f} cm, Front={:.1f} cm, Right={:.1f} cm".format(
                        left, front, right
                    )
                )

                if left > right:
                    self.turn_left()
                else:
                    self.turn_right()

                time.sleep(TURN_DURATION_SEC)
                self.stop()
                time.sleep(LOOP_DELAY_SEC)
        except KeyboardInterrupt:
            print("\nStopping obstacle avoidance.")
        finally:
            self.cleanup()

    def cleanup(self):
        try:
            self.stop()
            self.servo.set_servo_pwm(SERVO_CHANNEL, FRONT_ANGLE)
        finally:
            self.ultrasonic.close()
            self.motor.close()


if __name__ == "__main__":
    car = ObstacleAvoidanceCar()
    car.run()
