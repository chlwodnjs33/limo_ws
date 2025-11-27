#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import actionlib
import numpy as np
import math
from sensor_msgs.msg import LaserScan
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from geometry_msgs.msg import Quaternion
from tf.transformations import quaternion_from_euler

class SmartGapNavigator:
    def __init__(self):
        rospy.init_node('smart_gap_navigator')
        self.scan_sub = rospy.Subscriber('/limo/scan', LaserScan, self.scan_callback)
        self.latest_scan = None
        
        self.client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        rospy.loginfo("Waiting for move_base...")
        self.client.wait_for_server()
        rospy.loginfo("Connected to move_base!")

    def scan_callback(self, msg):
        self.latest_scan = msg

    def find_best_gap_and_go(self):
        if self.latest_scan is None:
            return

        scan = self.latest_scan
        ranges = np.array(scan.ranges)
        ranges[np.isinf(ranges)] = scan.range_max
        ranges[np.isnan(ranges)] = 0.0
        
        # 전방 120도만 확인
        mid_idx = len(ranges) // 2
        fov_width = int(len(ranges) * (120 / 360)) // 2 
        start_idx = mid_idx - fov_width
        end_idx = mid_idx + fov_width
        front_ranges = ranges[start_idx : end_idx]
        
        # 가장 넓은 틈 찾기
        threshold_dist = 1.5 
        best_idx = -1
        max_avg_dist = -1
        window_size = 30 

        for i in range(len(front_ranges) - window_size):
            window = front_ranges[i : i + window_size]
            avg_dist = np.mean(window)
            if avg_dist > max_avg_dist:
                max_avg_dist = avg_dist
                best_idx = i + (window_size // 2)

        if best_idx == -1:
            return

        real_idx = start_idx + best_idx
        angle = scan.angle_min + (real_idx * scan.angle_increment)
        target_dist = min(max_avg_dist, 2.0) # 2m 앞을 목표로
        
        target_x = target_dist * math.cos(angle)
        target_y = target_dist * math.sin(angle)
        
        rospy.loginfo(f"Target: x={target_x:.2f}, y={target_y:.2f}, Angle={math.degrees(angle):.1f}")

        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "base_link" 
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = target_x
        goal.target_pose.pose.position.y = target_y
        q = quaternion_from_euler(0, 0, angle)
        goal.target_pose.pose.orientation = Quaternion(*q)

        self.client.send_goal(goal)
        self.client.wait_for_result(rospy.Duration(2.0)) # 2초마다 갱신

if __name__ == '__main__':
    try:
        navigator = SmartGapNavigator()
        while not rospy.is_shutdown():
            navigator.find_best_gap_and_go()
            rospy.sleep(0.5)
    except rospy.ROSInterruptException:
        pass