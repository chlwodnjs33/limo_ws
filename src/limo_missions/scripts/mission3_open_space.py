#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

KP_TURN = 1.8
MAX_W   = 1.6

MAX_V   = 0.22
MID_V   = 0.12
MIN_V   = 0.05

FRONT_STOP = 0.18
FRONT_SLOW = 0.45

LEFT_ANGLE  = np.deg2rad(60)     # 왼쪽 벽 방향
RIGHT_ANGLE = -np.deg2rad(60)    # 오른쪽 벽 방향

class Mission3_LeftRight:
    def __init__(self):
        rospy.init_node("mission3_left_right")

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/limo/scan", LaserScan, self.cb)

    def cb(self, msg):
        rng = np.array(msg.ranges)
        ang = np.linspace(msg.angle_min, msg.angle_max, len(rng))

        rng = np.where(np.isfinite(rng), rng, 10.0)

        # 전면
        idx_front = np.where(np.abs(ang) < np.deg2rad(6))[0]
        front = np.min(rng[idx_front])

        # 왼쪽 벽
        idx_L = np.argmin(np.abs(ang - LEFT_ANGLE))
        left = rng[idx_L]

        # 오른쪽 벽
        idx_R = np.argmin(np.abs(ang - RIGHT_ANGLE))
        right = rng[idx_R]

        twist = Twist()

        if front < FRONT_STOP:
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            return

        # 핵심: 벽 거리 비교 → gap 방향 결정
        # 오른쪽 벽까지의 거리가 더 멀면 → 오른쪽이 빈공간!
        diff = right - left

        # diff > 0 → 오른쪽이 더 멀다 → 오른쪽으로 턴(음수 조향)
        # diff < 0 → 왼쪽이 더 멀다 → 왼쪽으로 턴(양수 조향)
        steer = KP_TURN * np.clip(diff, -1.0, 1.0)

        steer = np.clip(steer, -MAX_W, MAX_W)

        if front < FRONT_SLOW:
            v = MID_V
        else:
            v = MAX_V

        twist.linear.x = v
        twist.angular.z = steer

        rospy.loginfo_throttle(
            0.15, f"L={left:.2f}, R={right:.2f}, front={front:.2f}, diff={diff:.2f}, w={steer:.2f}"
        )

        self.cmd_pub.publish(twist)


if __name__ == "__main__":
    Mission3_LeftRight()
    rospy.spin()
