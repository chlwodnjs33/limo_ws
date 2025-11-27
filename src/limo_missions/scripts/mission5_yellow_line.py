#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

# ===== 파라미터 =====
KP_STEER      = 0.005   # 조향 이득
BASE_SPEED    = 0.10
NO_LINE_SPEED = 0.04
MAX_STEER     = 1.2

CENTER_ALPHA  = 0.4     # 중앙값 필터 비율 (0~1)
MIN_LANE_SPAN = 80      # lane 폭이 이 픽셀보다 작으면 무시

DEBUG = False


class LaneEdgeCenter:
    def __init__(self):
        rospy.init_node("lane_edge_center")

        self.bridge = CvBridge()
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/limo/color/image_raw", Image, self.img_cb)

        self.last_center = None

    def img_cb(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h, w, _ = frame.shape

        # ===== ROI: 아래쪽 40% =====
        y_start = int(h * 0.60)
        roi = frame[y_start:h, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # --- 노란색 마스크 ---
        lower_yellow = np.array([15, 70, 70])
        upper_yellow = np.array([35, 255, 255])
        mask_y = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # --- 흰색 마스크 ---
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 40, 255])
        mask_w = cv2.inRange(hsv, lower_white, upper_white)

        # 둘 다 합친 전체 차선 마스크
        lane_mask = cv2.bitwise_or(mask_y, mask_w)

        # 노이즈 제거
        kernel = np.ones((3, 3), np.uint8)
        lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel, iterations=2)

        # ===== 좌/우 가장 바깥 x 찾기 =====
        ys, xs = np.where(lane_mask > 0)

        center = None

        if xs.size > 0:
            left_edge  = np.min(xs)
            right_edge = np.max(xs)
            span = right_edge - left_edge

            if span > MIN_LANE_SPAN:
                center = 0.5 * (left_edge + right_edge)

        # 중앙값 필터링 (갑자기 튀는 것 방지)
        if center is not None and self.last_center is not None:
            center = CENTER_ALPHA * center + (1.0 - CENTER_ALPHA) * self.last_center

        twist = Twist()

        if center is not None:
            self.last_center = center

            desired_x = w / 2.0
            error = center - desired_x

            steer = -KP_STEER * error
            steer = max(-MAX_STEER, min(MAX_STEER, steer))

            twist.linear.x = BASE_SPEED
            twist.angular.z = steer
        else:
            # 차선을 못 찾으면 천천히 직진
            twist.linear.x = NO_LINE_SPEED
            twist.angular.z = 0.0

        self.cmd_pub.publish(twist)

        if DEBUG:
            vis = cv2.cvtColor(lane_mask, cv2.COLOR_GRAY2BGR)
            if center is not None:
                cv2.circle(vis, (int(center), vis.shape[0]//2), 6, (0, 0, 255), -1)
            cv2.line(vis, (int(w/2), 0), (int(w/2), vis.shape[0]), (255, 0, 0), 2)
            cv2.imshow("lane_mask", vis)
            cv2.waitKey(1)


if __name__ == "__main__":
    LaneEdgeCenter()
    rospy.spin()
