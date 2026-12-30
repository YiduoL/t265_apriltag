#!/usr/bin/env python3
"""
tag_detector_node: T265 fisheye -> rectified pinhole image -> AprilTag 36h11 -> solvePnP.

Subscribes (remap these in the launch file):
  fisheye/image_raw     sensor_msgs/Image        raw 848x800 mono8 fisheye image
  fisheye/camera_info   sensor_msgs/CameraInfo   factory calibration (equidistant / Kannala-Brandt 4)

Publishes (in this node's private namespace, e.g. /t265_apriltag/...):
  ~image_rect           sensor_msgs/Image        undistorted pinhole image, only sent if somebody subscribes
  ~camera_info_rect     sensor_msgs/CameraInfo   pinhole intrinsics of ~image_rect (no distortion)
  ~debug_image          sensor_msgs/Image        ~image_rect with tag outlines, axes and distances drawn
  ~detections           t265_apriltag/TagDetectionArray   id, distance, pose, corners of every tag
  ~detections_body      t265_apriltag/TagDetectionArray   same tags relative to the drone body (~body_frame),
                                                 sent only while a tag is seen and the camera mounting is in TF
  ~poses                geometry_msgs/PoseArray  same poses as ~detections, viewable in RViz
  TF                    <camera optical frame> -> tag_<id>

Parameters:
  ~tag_size   (float, m)   black-square edge length            default 0.3008
  ~tag_ids    (string)     only these tag ids are reported, e.g. "0" or "0,3"; "all" = every id.  default "0"
                           Every reported tag is taken to have ~tag_size: a tag of another size would get a
                           wrong distance, so leave it out.
  ~fov_deg    (float, deg) horizontal FOV of the rectified view default 100
  ~out_size   (int, px)    rectified image is out_size x out_size default 700
  ~publish_tf (bool)       broadcast tag_<id> frames            default true
  ~tag_rot180 (bool)       turn the tag frame 180 deg about its normal, default false.
                           OpenCV's 36h11 pictures are upside down compared with the official AprilTag
                           ones: use true if the printed tag is an official picture.
  ~body_frame (string)     drone body frame for ~detections_body, default base_link
  ~detector (string)       cpu (default): OpenCV on the CPU, about 7 images/s on a Jetson Orin Nano.
                           cuda: undistort and find the tags on the GPU, fast enough for every image.
                           Needs gpu/libtagcuda.so (run gpu/build.sh once); without it the CPU is used.
  ~cuda_lib (string)       path of libtagcuda.so, default <this package>/gpu/libtagcuda.so
  ~min_ambiguity_ratio (float)  see TagDetection.orientation_reliable, default 2.0
"""
import ctypes
import math
import os

import cv2
import numpy as np
import rospkg
import rospy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header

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


def quat_to_rot(q):
    """(x, y, z, w), any length -> 3x3 rotation matrix."""
    x, y, z, w = np.array(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def make_pose(R, t):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = t
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = rot_to_quat(R)
    return pose


def number_param(name, default, low, high):
    """Read a numeric parameter; stop the node if it is not a number in [low, high]."""
    value = rospy.get_param(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError("parameter %s = %r is invalid, expected a number from %g to %g" % (name, value, low, high))
    return value


def reproj_rms(obj_pts, img_pts, rvec, tvec, K):
    """RMS distance (px) between the measured corners and the corners predicted by a pose."""
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, None)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))


class CudaFinder:
    """Undistorts the fisheye image and finds the tags on the GPU, see gpu/tagcuda.cpp."""

    class Tag(ctypes.Structure):
        _fields_ = [("id", ctypes.c_int32), ("hamming", ctypes.c_int32), ("refined", ctypes.c_int32),
                    ("corners", ctypes.c_float * 8), ("rough", ctypes.c_float * 8)]

    MAX_TAGS = 32
    MAX_HAMMING = 2       # wrong bits accepted in a tag's code; two 36h11 codes differ in at least 11 bits
    TILE_SIZE = 4         # px, window of cuAprilTags' adaptive threshold (NVIDIA's default)
    ORDER = [2, 3, 0, 1]  # cuAprilTags' corner order -> the order cv2.aruco returns, so both give the same pose

    def __init__(self, lib_path, K, D, K_rect, out_size, in_size, tag_size):
        """K, D: fisheye calibration. K_rect: pinhole matrix of the out_size x out_size rectified image."""
        self.lib = ctypes.CDLL(lib_path)
        self.lib.tagcuda_create.restype = ctypes.c_void_p
        self.lib.tagcuda_create.argtypes = ([ctypes.c_int] * 4 + [ctypes.c_void_p] * 2 + [ctypes.c_int]
                                            + [ctypes.c_float] * 5 + [ctypes.c_char_p, ctypes.c_int])
        self.lib.tagcuda_detect.restype = ctypes.c_int
        self.lib.tagcuda_detect.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                            ctypes.POINTER(self.Tag), ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.tagcuda_destroy.restype = None
        self.lib.tagcuda_destroy.argtypes = [ctypes.c_void_p]
        n = out_size
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_rect, (n, n), cv2.CV_32FC1)
        map_x, map_y = np.ascontiguousarray(map_x, np.float32), np.ascontiguousarray(map_y, np.float32)
        err = ctypes.create_string_buffer(256)
        self.handle = self.lib.tagcuda_create(in_size[0], in_size[1], n, n, map_x.ctypes.data, map_y.ctypes.data,
                                              self.TILE_SIZE, K_rect[0, 0], K_rect[1, 1], K_rect[0, 2], K_rect[1, 2],
                                              tag_size, err, len(err))
        if not self.handle:
            raise RuntimeError(err.value.decode() or "tagcuda_create failed")
        self.tags = (self.Tag * self.MAX_TAGS)()
        self.rect = np.empty((n, n), np.uint8)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.tagcuda_destroy(self.handle)

    def find(self, raw, want_rect):
        """Raw fisheye image -> ([(id, 4x2 corners in the rectified image)], rectified image or None).

        The rectified image is only fetched from the GPU if want_rect; it is overwritten by the next call.
        """
        raw = np.ascontiguousarray(raw)
        count = self.lib.tagcuda_detect(self.handle, raw.ctypes.data, raw.strides[0], self.tags, self.MAX_TAGS,
                                        self.rect.ctypes.data if want_rect else None, None)
        if count < 0:
            raise RuntimeError("tagcuda_detect error %d" % count)
        # a tag whose corners could not be refined is left out: its position would be centimetres off
        tags = [(t.id, np.array(t.corners, dtype=np.float64).reshape(4, 2)[self.ORDER])
                for t in self.tags[:min(count, self.MAX_TAGS)] if t.refined and t.hamming <= self.MAX_HAMMING]
        return tags, (self.rect if want_rect else None)


class TagDetectorNode:
    def __init__(self):
        # ---- parameters (rosparam, set from the launch file) ----
        self.tag_size = float(number_param("~tag_size", 0.3008, 0.01, 1.0))   # metres, not cm
        wanted = str(rospy.get_param("~tag_ids", "0")).replace(",", " ").split()
        self.tag_ids = None if "all" in wanted else {int(v) for v in wanted}
        self.fov_deg = float(number_param("~fov_deg", 100.0, 10.0, 150.0))
        self.out_size = int(number_param("~out_size", 700, 100, 3000))
        self.publish_tf = rospy.get_param("~publish_tf", True)
        self.tag_rot180 = rospy.get_param("~tag_rot180", False)
        self.min_ambiguity_ratio = float(number_param("~min_ambiguity_ratio", 2.0, 1.0, 100.0))

        self.body_frame = rospy.get_param("~body_frame", "base_link")
        self.detector = rospy.get_param("~detector", "cpu")
        if self.detector not in ("cpu", "cuda"):
            raise ValueError("parameter ~detector = %r is invalid, expected cpu or cuda" % (self.detector,))
        self.cuda_lib = rospy.get_param("~cuda_lib", "") or os.path.join(
            rospkg.RosPack().get_path("t265_apriltag"), "gpu", "libtagcuda.so")

        self.bridge = CvBridge()
        # (map1, map2, K_rect, info_rect, (width, height), CudaFinder or None), built from CameraInfo. Replaced
        # as a whole, because on_info and on_image run in different threads.
        self.calib = None
        self.calib_key = None     # the CameraInfo values self.calib was built from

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
        self.pub_body = rospy.Publisher("~detections_body", TagDetectionArray, queue_size=10)
        self.pub_poses = rospy.Publisher("~poses", PoseArray, queue_size=10)
        self.tf_br = tf2_ros.TransformBroadcaster() if self.publish_tf else None

        # where the camera sits on the body is read from TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # ---- subscribers (callbacks run in rospy's subscriber threads) ----
        rospy.Subscriber("fisheye/camera_info", CameraInfo, self.on_info, queue_size=1)
        rospy.Subscriber("fisheye/image_raw", Image, self.on_image, queue_size=1, buff_size=2 ** 24)

        rospy.loginfo("tag_detector_node: tag_size=%.3f m, rectified %dx%d @ %.0f deg, detector %s",
                      self.tag_size, self.out_size, self.out_size, self.fov_deg, self.detector)

    # Build the fisheye -> pinhole remap tables from the camera's own calibration; rebuild if it changes.
    def on_info(self, msg):
        key = (msg.width, msg.height, msg.distortion_model, tuple(msg.K), tuple(msg.D))
        if key == self.calib_key:
            return
        if (msg.distortion_model != "equidistant" or len(msg.D) < 4 or msg.width <= 0 or msg.height <= 0
                or not np.all(np.isfinite(list(msg.K) + list(msg.D))) or msg.K[0] <= 0 or msg.K[4] <= 0):
            rospy.logerr_throttle(5, "ignoring invalid camera_info: model=%r size=%dx%d K=%s D=%s" % (
                msg.distortion_model, msg.width, msg.height, list(msg.K), list(msg.D)))
            return
        K = np.array(msg.K, dtype=np.float64).reshape(3, 3)
        D = np.array(msg.D[:4], dtype=np.float64).reshape(4, 1)
        n = self.out_size
        f = (n / 2.0) / math.tan(math.radians(self.fov_deg / 2.0))
        K_rect = np.array([[f, 0, n / 2.0], [0, f, n / 2.0], [0, 0, 1]], dtype=np.float64)
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_rect, (n, n), cv2.CV_16SC2)

        info = CameraInfo()
        info.width = info.height = n
        info.distortion_model = "plumb_bob"
        info.D = [0.0] * 5
        info.K = K_rect.ravel().tolist()
        info.R = np.eye(3).ravel().tolist()
        info.P = [f, 0, n / 2.0, 0, 0, f, n / 2.0, 0, 0, 0, 1, 0]
        finder = None
        if self.detector == "cuda":
            try:
                finder = CudaFinder(self.cuda_lib, K, D, K_rect, n, (msg.width, msg.height), self.tag_size)
            except (OSError, AttributeError, RuntimeError) as e:
                rospy.logerr("the GPU detector cannot be used, using the slower CPU one: %s" % e)
        self.calib = (map1, map2, K_rect, info, (msg.width, msg.height), finder)
        self.calib_key = key
        rospy.loginfo("got camera_info (%s), fx=%.1f -> rectified f=%.1f, tags are found on the %s",
                      msg.distortion_model, K[0, 0], f, "GPU" if finder is not None else "CPU")

    def solve_pose(self, img_pts, K_rect):
        """Four corners -> (rvec, tvec, R, reliable), or None.

        A flat square seen almost head-on or from far away fits two different tilts. The better fit is
        returned; reliable is False when the other one is clearly different and fits nearly as well.
        """
        # OpenCV 4.2 raises an error unless a float array is passed for reprojectionError.
        count, rvecs, tvecs, _ = cv2.solvePnPGeneric(self.obj_pts, img_pts, K_rect, None,
                                                     flags=cv2.SOLVEPNP_IPPE_SQUARE,
                                                     reprojectionError=np.zeros((2, 1)))
        sols = [(reproj_rms(self.obj_pts, img_pts, r, t, K_rect), r, t) for r, t in zip(rvecs, tvecs)
                if np.all(np.isfinite(r)) and np.all(np.isfinite(t)) and t[2] > 0]
        if not count or not sols:
            return None
        sols.sort(key=lambda s: s[0])
        err, rvec, tvec = sols[0]
        R, _ = cv2.Rodrigues(rvec)
        reliable = True
        if len(sols) > 1:
            R2, _ = cv2.Rodrigues(sols[1][1])
            angle = math.degrees(math.acos(max(-1.0, min(1.0, float(R[:, 2].dot(R2[:, 2]))))))
            reliable = angle < 10.0 or sols[1][0] >= self.min_ambiguity_ratio * err
        if self.tag_rot180:
            R = R.dot(np.diag([-1.0, -1.0, 1.0]))
            rvec, _ = cv2.Rodrigues(R)
        return rvec, tvec, R, reliable

    def camera_in_body(self, camera_frame):
        """Camera mounting (R, t) in the body frame from TF, or None if it is not known."""
        try:
            # Time(0) = latest: the camera is fixed to the body, so the image time does not matter.
            tf = self.tf_buffer.lookup_transform(self.body_frame, camera_frame, rospy.Time(0)).transform
        except tf2_ros.TransformException as e:
            rospy.logwarn_throttle(5, "tag seen, but ~detections_body not sent, camera mounting unknown: %s" % e)
            return None
        q, p = tf.rotation, tf.translation
        return quat_to_rot((q.x, q.y, q.z, q.w)), np.array([p.x, p.y, p.z])

    def to_body(self, det_arr, cam_poses, R_bc, t_bc):
        """The same detections, with pose and distance measured from the body frame's origin."""
        header = Header(stamp=det_arr.header.stamp, frame_id=self.body_frame)
        out = TagDetectionArray(header=header)
        for d, (R, t) in zip(det_arr.detections, cam_poses):
            t_body = R_bc.dot(t) + t_bc
            out.detections.append(TagDetection(
                id=d.id, size=d.size, distance=float(np.linalg.norm(t_body)), pose=make_pose(R_bc.dot(R), t_body),
                orientation_reliable=d.orientation_reliable, corners=d.corners))
        return out

    def on_image(self, msg):
        calib = self.calib
        if calib is None:
            rospy.logwarn_throttle(5, "waiting for camera_info ...")
            return
        map1, map2, K_rect, info_rect, size, finder = calib
        if (msg.width, msg.height) != size:
            rospy.logerr_throttle(5, "image is %dx%d but camera_info is for %dx%d, skipping" % (
                msg.width, msg.height, size[0], size[1]))
            return
        raw = self.bridge.imgmsg_to_cv2(msg, "mono8")
        want_debug = self.pub_debug.get_num_connections() > 0
        want_rect = want_debug or self.pub_rect.get_num_connections() > 0

        tags = None               # [(id, 4x2 corners in the rectified image)]
        if finder is not None:
            try:
                tags, rect = finder.find(raw, want_rect)
            except RuntimeError as e:
                rospy.logerr_throttle(5, "GPU detector failed, using the CPU for this image: %s" % e)
        if tags is None:
            rect = cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)
            corners, ids, _ = self.aruco.detectMarkers(rect, self.dictionary, parameters=self.params)
            tags = [] if ids is None else [(int(i), c.reshape(4, 2).astype(np.float64))
                                           for i, c in zip(ids.ravel(), corners)]

        if self.tag_ids is not None:              # tags of another size are left out
            tags = [(i, c) for i, c in tags if i in self.tag_ids]

        # Same timestamp and frame as the input: the rectified image is the same camera, just re-projected.
        header = msg.header
        if self.pub_rect.get_num_connections() > 0 and rect is not None:
            rect_msg = self.bridge.cv2_to_imgmsg(rect, "mono8")
            rect_msg.header = header
            self.pub_rect.publish(rect_msg)
        info_rect.header = header
        self.pub_info.publish(info_rect)

        det_arr = TagDetectionArray(header=header)
        pose_arr = PoseArray(header=header)
        cam_poses = []            # (R, t) of each entry of det_arr
        want_debug = want_debug and rect is not None
        vis = cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR) if want_debug else None
        zero_d = np.zeros(5)

        if tags:
            if want_debug:
                self.aruco.drawDetectedMarkers(vis, [c.reshape(1, 4, 2).astype(np.float32) for _, c in tags],
                                               np.array([[i] for i, _ in tags], dtype=np.int32))
            for tag_id, img_pts in tags:
                solved = self.solve_pose(img_pts, K_rect)
                if solved is None:
                    continue
                rvec, tvec, R, reliable = solved
                t = tvec.ravel()
                pose = make_pose(R, t)

                det = TagDetection(id=tag_id, size=self.tag_size, distance=float(np.linalg.norm(t)),
                                   pose=pose, orientation_reliable=reliable, corners=img_pts.ravel().tolist())
                det_arr.detections.append(det)
                cam_poses.append((R, t))
                pose_arr.poses.append(pose)

                # TF cannot carry the flag, so a doubtful orientation is not broadcast.
                if self.tf_br is not None and reliable:
                    tf = TransformStamped()
                    tf.header = header
                    tf.child_frame_id = "tag_%d" % tag_id
                    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = t
                    tf.transform.rotation = pose.orientation
                    self.tf_br.sendTransform(tf)

                if want_debug:
                    self.aruco.drawAxis(vis, K_rect, zero_d, rvec, tvec, self.tag_size * 0.6)
                    cx, cy = img_pts.mean(0).astype(int)
                    cv2.putText(vis, "id%d %.2fm%s" % (tag_id, det.distance, "" if reliable else " ?"), (cx - 50, cy - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        self.pub_det.publish(det_arr)
        self.pub_poses.publish(pose_arr)
        mount = self.camera_in_body(header.frame_id) if cam_poses else None
        if mount is not None:
            self.pub_body.publish(self.to_body(det_arr, cam_poses, *mount))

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
