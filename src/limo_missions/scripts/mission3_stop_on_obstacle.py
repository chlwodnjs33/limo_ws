#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import math
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

# ===== 파라미터 =====
MAX_SPEED      = 0.18
MIN_SPEED      = 0.05

STOP_DIST      = 0.30       # 전방 회피 시작 거리
FREE_DIST      = 0.35       # "빈 공간"으로 볼 최소 거리 (통로 폭에 맞게 낮춤)

KP_TURN        = 1.2
EDGE_MARGIN    = math.radians(20)
SMOOTH_ALPHA   = 0.85

# === 회피/바이어스 파라미터 ===
EVADE1_TIME    = 0.30          # EVADE1 동안 도는 시간 (커질수록 더 크게 턴)
EVADE1_SPEED   = 2.5           # EVADE1 각속도
EVADE2_TIME    = 0.22          # 갭 안으로 전진 시간
EVADE3_TIME    = 0.22          # 반대방향 미세 조향 시간

WALL_BIAS      = math.radians(10)   # EVADE 직후 잠깐 쓸 기본 bias
BIAS_TIME      = 1.0                # EVADE 끝난 후 얼마 동안 bias 유지할지 (초)


class Mission3:
    def __init__(self):
        self.pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/limo/scan", LaserScan, self.cb)

        self.mode = "GAP"        # GAP / EVADE1 / EVADE2 / EVADE3 / STRAIGHT
        self.evade_dir = 0       # +1: 왼쪽 빈공간, -1: 오른쪽 빈공간
        self.evade_end = rospy.Time.now()

        self.prev_angle = 0.0
        self.clear_cnt = 0

        self.latest_sector_r = None
        self.latest_sector_a = None

        # 벽 쪽으로 더 붙어 가는 bias 유지 시간
        self.bias_end = rospy.Time.now()

    def cb(self, msg):
        now = rospy.Time.now()

        ranges = np.array(msg.ranges, dtype=float)
        max_r = msg.range_max
        ranges[~np.isfinite(ranges)] = max_r
        ranges[ranges <= 0.01] = max_r

        ang_min = msg.angle_min
        ang_inc = msg.angle_increment
        n = len(ranges)
        angles = ang_min + np.arange(n) * ang_inc

        cmd = Twist()

        # ------------------------
        # front distance
        # ------------------------
        front_mask = np.abs(angles) < math.radians(30)
        front = ranges[front_mask]
        front_min = np.min(front) if front.size > 0 else max_r

        # ============================================
        # STRAIGHT MODE (게이트 통과 이후 직진)
        # ============================================
        if self.mode == "STRAIGHT":
            if front_min < STOP_DIST:
                cmd.angular.z = 0.9
                cmd.linear.x = 0.0
            else:
                cmd.angular.z = 0.0
                cmd.linear.x = MAX_SPEED
            self.pub.publish(cmd)
            return

        # ============================================
        # EVADE1 — 빈 공간 방향으로 깊게 턴
        # ============================================
        if self.mode == "EVADE1":
            if now < self.evade_end:
                cmd.linear.x = 0.0
                cmd.angular.z = self.evade_dir * EVADE1_SPEED
                self.pub.publish(cmd)
                return
            else:
                # 다음 단계: 살짝 전진
                self.mode = "EVADE2"
                self.evade_end = now + rospy.Duration(EVADE2_TIME)
                return

        # ============================================
        # EVADE2 — gap 안쪽으로 약간 전진
        # ============================================
        if self.mode == "EVADE2":
            if now < self.evade_end:
                cmd.linear.x = 0.12       # 안쪽으로 들어가기
                cmd.angular.z = 0.0
                self.pub.publish(cmd)
                return
            else:
                # 다음 단계: 반대방향으로 가볍게 조향해서 중앙 복귀
                self.mode = "EVADE3"
                self.evade_end = now + rospy.Duration(EVADE3_TIME)
                return

        # ============================================
        # EVADE3 — 반대 방향 약간 조향 → 중앙 정렬
        # ============================================
        if self.mode == "EVADE3":
            if now < self.evade_end:
                cmd.linear.x = 0.10
                cmd.angular.z = -self.evade_dir * 1.2
                self.pub.publish(cmd)
                return
            else:
                # GAP 모드 복귀
                self.mode = "GAP"
                self.prev_angle = 0.0
                self.bias_end = now + rospy.Duration(BIAS_TIME)
                return

        # ============================================
        # GAP MODE — 평상시 빈공간 중심 추종
        # ============================================
        # 1) 전방이 너무 가까우면 → 회피 시작
        if front_min < STOP_DIST:

            # 좌/우 어디가 더 열려 있는지 계산
            left_mask  = (angles > math.radians(10)) & (angles < math.radians(60))
            right_mask = (angles < -math.radians(10)) & (angles > -math.radians(60))

            left_avg  = np.mean(ranges[left_mask])  if np.any(left_mask) else 0.0
            right_avg = np.mean(ranges[right_mask]) if np.any(right_mask) else 0.0

            self.evade_dir = +1 if left_avg > right_avg else -1

            # EVADE1 시작 (딥 턴)
            self.mode = "EVADE1"
            self.evade_end = now + rospy.Duration(EVADE1_TIME)
            rospy.loginfo(f">>> EVADE start, dir={self.evade_dir}, front={front_min:.2f}")
            return

        # 2) 게이트 통과 판정
        wide_mask = np.abs(angles) < math.radians(60)
        wide = ranges[wide_mask]
        wide_min = np.min(wide) if wide.size > 0 else max_r

        if wide_min > 1.0:
            self.clear_cnt += 1
        else:
            self.clear_cnt = 0

        if self.clear_cnt >= 12:
            self.mode = "STRAIGHT"
            self.prev_angle = 0.0
            rospy.loginfo(">>> SWITCH TO STRAIGHT")
            self.pub.publish(Twist())
            return

        # ============================================
        # 빈 공간 탐색 (GAP 정상 로직)
        # ============================================
        SEARCH_ANGLE = math.radians(80)  # -80도 ~ +80도
        search_mask = (angles > -SEARCH_ANGLE) & (angles < SEARCH_ANGLE)
        idx = np.where(search_mask)[0]

        if idx.size == 0:
            self.pub.publish(Twist())
            return

        s0, s1 = idx[0], idx[-1] + 1
        sector_r = ranges[s0:s1].copy()
        sector_a = angles[s0:s1].copy()

        # 너무 먼 값(예: 3m, 8m)은 1.5m로 잘라서 "가짜 멀리 있는 벽" 영향 줄이기
        sector_r = np.minimum(sector_r, 1.5)

        self.latest_sector_r = sector_r
        self.latest_sector_a = sector_a

        # FREE_DIST 기준으로 "빈 공간" 판단 (0.35m 이상이면 free)
        free = sector_r > FREE_DIST

        best_len = 0
        best_start = None
        cur = None

        for i, ok in enumerate(free):
            if ok:
                if cur is None:
                    cur = i
            else:
                if cur is not None:
                    L = i - cur
                    if L > best_len:
                        best_len = L
                        best_start = cur
                    cur = None

        if cur is not None:
            L = len(free) - cur
            if L > best_len:
                best_len = L
                best_start = cur

        if best_len == 0:
            # free 구간이 없으면 그냥 가장 먼 방향
            center_idx = int(np.argmax(sector_r))
        else:
            g0 = best_start
            g1 = best_start + best_len

            margin = max(1, int(abs(EDGE_MARGIN / ang_inc)))
            g0 += margin
            g1 -= margin

            if g1 <= g0:
                center_idx = (g0 + g1) // 2
            else:
                L = g1 - g0
                third = L // 3
                inner_start = g0 + third
                inner_end = g1 - third

                if inner_end <= inner_start:
                    center_idx = (g0 + g1) // 2
                else:
                    local = sector_r[inner_start:inner_end]
                    center_idx = inner_start + np.argmax(local)

        target_angle = sector_a[center_idx]

        # ===========================
        # 추가: 갭 안에서 왼쪽/오른쪽에 따라 더 치우치기
        # ===========================
        if self.clear_cnt < 12:  # 아직 게이트 안이라고 보고
            # 왼쪽 갭일 때: 더 왼쪽(양수)으로 6도 정도 더 틀기
            if self.evade_dir == +1:
                target_angle += math.radians(6.0)
            # 오른쪽 갭일 때: 살짝만 오른쪽으로 (원래도 잘 된다고 했으니 약하게)
            elif self.evade_dir == -1:
                target_angle += math.radians(-2.0)

        # EVADE 직후에는 잠시 벽 쪽으로 치우치게 (기존 로직 유지)
        if now < self.bias_end and self.evade_dir != 0:
            target_angle += WALL_BIAS * self.evade_dir

        # smoothing
        target_angle = SMOOTH_ALPHA * self.prev_angle + (1.0 - SMOOTH_ALPHA) * target_angle
        self.prev_angle = target_angle

        cmd.angular.z = KP_TURN * target_angle
        ang_norm = min(abs(target_angle) / math.radians(60), 1.0)
        cmd.linear.x = MIN_SPEED + (MAX_SPEED - MIN_SPEED) * (1.0 - ang_norm)

        self.pub.publish(cmd)


if __name__ == "__main__":
    rospy.init_node("mission3_s_curve_final")
    node = Mission3()
    rospy.spin()
