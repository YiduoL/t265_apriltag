#!/usr/bin/env python3
"""
tag_detector_node: T265 fisheye -> rectified pinhole image -> AprilTag 36h11 -> solvePnP.

Subscribes (remap these in the launch file):
  fisheye/image_raw     sensor_msgs/Image        raw 848x800 mono8 fisheye image
  fisheye/camera_info   sensor_msgs/CameraInfo   factory calibration (equidistant / Kannala-Brandt 4)

Publishes (in this node's private namespace, e.g. /t265_apriltag/...):
  ~image_rect           sensor_msgs/Image        undistorted pinhole image
  ~camera_info_rect     sensor_msgs/CameraInfo   pinhole intrinsics of ~image_rect (no distortion)
  ~debug_image          sensor_msgs/Image        ~image_rect with tag outlines, axes and distances drawn
  ~detections           t265_apriltag/TagDetectionArray   id, distance, pose, corners of every tag
  ~poses                geometry_msgs/PoseArray  same poses, viewable in RViz
  TF                    <camera optical frame> -> tag_<id>

Parameters:
  ~tag_size   (float, m)   black-square edge length            default 0.144
  ~fov_deg    (float, deg) horizontal FOV of the rectified view default 100
  ~out_size   (int, px)    rectified image is out_size x out_size default 700
  ~publish_tf (bool)       broadcast tag_<id> frames            default true
"""
import math

import cv2
import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, TransformStamped
from sensor_msgs.msg import CameraInfo, Image

from t265_apriltag.msg import TagDetection, TagDetectionArray


def rot_to_quat(R):
    """3x3 rotation matrix -> (x, y, z, w)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)


class TagDetectorNode:
    def __init__(self):
        # ---- parameters (rosparam, set from the launch file) ----
        self.tag_size = rospy.get_param("~tag_size", 0.144)
        self.fov_deg = rospy.get_param("~fov_deg", 100.0)
        self.out_size = int(rospy.get_param("~out_size", 700))
        self.publish_tf = rospy.get_param("~publish_tf", True)

        self.bridge = CvBridge()
        self.maps = None          # undistortion lookup tables, built from the first CameraInfo
        self.K_rect = None
        self.info_rect = None

        aruco = cv2.aruco
        self.aruco = aruco
        self.dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
        self.params = aruco.DetectorParameters_create()
        self.params.cornerRefinementMethod = aruco.CORNER_REFINE_APRILTAG
        h = self.tag_size / 2.0
        # tag corners in the tag's own frame, same order OpenCV returns them (TL, TR, BR, BL)
        self.obj_pts = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)

        # ---- publishers ----
        self.pub_rect = rospy.Publisher("~image_rect", Image, queue_size=1)
        self.pub_info = rospy.Publisher("~camera_info_rect", CameraInfo, queue_size=1)
        self.pub_debug = rospy.Publisher("~debug_image", Image, queue_size=1)
        self.pub_det = rospy.Publisher("~detections", TagDetectionArray, queue_size=10)
        self.pub_poses = rospy.Publisher("~poses", PoseArray, queue_size=10)
        self.tf_br = tf2_ros.TransformBroadcaster() if self.publish_tf else None

        # ---- subscribers (callbacks run in rospy's subscriber threads) ----
        rospy.Subscriber("fisheye/camera_info", CameraInfo, self.on_info, queue_size=1)
        rospy.Subscriber("fisheye/image_raw", Image, self.on_image, queue_size=1, buff_size=2 ** 24)

        rospy.loginfo("tag_detector_node: tag_size=%.3f m, rectified %dx%d @ %.0f deg",
                      self.tag_size, self.out_size, self.out_size, self.fov_deg)

    # Build the fisheye -> pinhole remap tables once, from the camera's own calibration.
    def on_info(self, msg):
        if self.maps is not None:
            return
        K = np.array(msg.K, dtype=np.float64).reshape(3, 3)
        D = np.array(msg.D[:4], dtype=np.float64).reshape(4, 1)
        n = self.out_size
        f = (n / 2.0) / math.tan(math.radians(self.fov_deg / 2.0))
        self.K_rect = np.array([[f, 0, n / 2.0], [0, f, n / 2.0], [0, 0, 1]], dtype=np.float64)
        self.maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), self.K_rect, (n, n), cv2.CV_16SC2)

        info = CameraInfo()
        info.width = info.height = n
        info.distortion_model = "plumb_bob"
        info.D = [0.0] * 5
        info.K = self.K_rect.ravel().tolist()
        info.R = np.eye(3).ravel().tolist()
        info.P = [f, 0, n / 2.0, 0, 0, f, n / 2.0, 0, 0, 0, 1, 0]
        self.info_rect = info
        rospy.loginfo("got camera_info (%s), fx=%.1f -> rectified f=%.1f", msg.distortion_model, K[0, 0], f)

    def on_image(self, msg):
        if self.maps is None:
            rospy.logwarn_throttle(5, "waiting for camera_info ...")
            return
        raw = self.bridge.imgmsg_to_cv2(msg, "mono8")
        rect = cv2.remap(raw, self.maps[0], self.maps[1], cv2.INTER_LINEAR)

        # Same timestamp and frame as the input: the rectified image is the same camera, just re-projected.
        header = msg.header
        rect_msg = self.bridge.cv2_to_imgmsg(rect, "mono8")
        rect_msg.header = header
        self.pub_rect.publish(rect_msg)
        self.info_rect.header = header
        self.pub_info.publish(self.info_rect)

        corners, ids, _ = self.aruco.detectMarkers(rect, self.dictionary, parameters=self.params)
        det_arr = TagDetectionArray(header=header)
        pose_arr = PoseArray(header=header)
        want_debug = self.pub_debug.get_num_connections() > 0
        vis = cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR) if want_debug else None
        zero_d = np.zeros(5)

        if ids is not None:
            if want_debug:
                self.aruco.drawDetectedMarkers(vis, corners, ids)
            for c, tag_id in zip(corners, ids.ravel()):
                img_pts = c.reshape(4, 2).astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(self.obj_pts, img_pts, self.K_rect, zero_d,
                                              flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                t = tvec.ravel()
                R, _ = cv2.Rodrigues(rvec)
                qx, qy, qz, qw = rot_to_quat(R)

                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = t
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw

                det = TagDetection(id=int(tag_id), size=self.tag_size, distance=float(np.linalg.norm(t)),
                                   pose=pose, corners=img_pts.ravel().tolist())
                det_arr.detections.append(det)
                pose_arr.poses.append(pose)

                if self.tf_br is not None:
                    tf = TransformStamped()
                    tf.header = header
                    tf.child_frame_id = "tag_%d" % tag_id
                    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = t
                    tf.transform.rotation = pose.orientation
                    self.tf_br.sendTransform(tf)

                if want_debug:
                    self.aruco.drawAxis(vis, self.K_rect, zero_d, rvec, tvec, self.tag_size * 0.6)
                    cx, cy = img_pts.mean(0).astype(int)
                    cv2.putText(vis, "id%d %.2fm" % (tag_id, det.distance), (cx - 50, cy - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        self.pub_det.publish(det_arr)
        self.pub_poses.publish(pose_arr)

        if want_debug:
            cv2.putText(vis, "tag size %.3f m   tags: %d" % (self.tag_size, len(det_arr.detections)),
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            for k, d in enumerate(det_arr.detections):
                p = d.pose.position
                cv2.putText(vis, "id %d  dist %.3f m  x %+.3f y %+.3f z %+.3f" % (d.id, d.distance, p.x, p.y, p.z),
                            (10, 50 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            dbg = self.bridge.cv2_to_imgmsg(vis, "bgr8")
            dbg.header = header
            self.pub_debug.publish(dbg)


if __name__ == "__main__":
    rospy.init_node("t265_apriltag")
    TagDetectorNode()
    rospy.spin()
