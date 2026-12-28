# t265_apriltag

ROS1 (Noetic) package that turns the Intel RealSense **T265** fisheye stream into a pinhole image and detects **AprilTag 36h11** markers, giving each tag's id, distance and 6-DoF pose with `solvePnP`.

Tested on a Jetson Orin NX (Ubuntu 20.04, ROS Noetic, librealsense 2.53.1, OpenCV 4.2).

## How it works

```
[realsense2_camera]
    /camera/fisheye1/image_raw     (sensor_msgs/Image, 848x800 mono8 fisheye)
    /camera/fisheye1/camera_info   (sensor_msgs/CameraInfo, equidistant / Kannala-Brandt 4)
        |
        v
[t265_apriltag]  1. undistort with cv2.fisheye (factory calibration) -> square pinhole image
                 2. detect AprilTag 36h11 (cv2.aruco)
                 3. solvePnP (IPPE_SQUARE) with the known tag size
        |
        +-- /t265_apriltag/image_rect         sensor_msgs/Image
        +-- /t265_apriltag/camera_info_rect   sensor_msgs/CameraInfo (pinhole, no distortion)
        +-- /t265_apriltag/debug_image        sensor_msgs/Image (outlines, axes, distances)
        +-- /t265_apriltag/detections         t265_apriltag/TagDetectionArray
        +-- /t265_apriltag/detections_body    t265_apriltag/TagDetectionArray, relative to the drone body
        +-- /t265_apriltag/poses              geometry_msgs/PoseArray
        +-- /tf                               camera_fisheye1_optical_frame -> tag_<id>
                                                (only while the orientation is reliable)
```

Poses are in the camera optical frame: x right, y down, z forward (metres).

Tag frame, looking at the upright tag: x right, y up, z out of the paper towards the viewer. OpenCV's 36h11 pictures are rotated 180 deg compared with the official AprilTag ones, so `tag_rot180` must match the printed tag. To check, hold the paper upright and look at the debug image: the red axis (x) must point right and the green axis (y) up. If both are reversed, change `tag_rot180`.

## Tag relative to the drone body

`/t265_apriltag/detections_body` gives every visible tag in `base_link` (x forward, y left, z up, metres). One message is sent per image in which a tag is seen, and nothing while no tag is seen. `header.stamp` is the image time.

The node must know where the camera sits on the drone. It reads this from TF (`base_link` -> camera). If the drone's software already publishes `base_link -> camera_pose_frame`, nothing has to be set. Otherwise give it to the launch file:

```bash
# x y z (m) yaw pitch roll (rad) of the T265 in base_link; example values, measure your own
roslaunch t265_apriltag t265_apriltag.launch camera:=true mount:="0.10 0 0.05 0 0 0"
```

Do not do both. Without either, `detections_body` is not sent and the node prints a warning.

## Messages

`TagDetection.msg`

| field | type | meaning |
|---|---|---|
| `id` | int32 | tag id |
| `size` | float64 | black-square edge used for PnP (m) |
| `distance` | float64 | camera (in `detections_body`: body origin) to tag centre (m) |
| `pose` | geometry_msgs/Pose | tag pose in the frame named by `header.frame_id` |
| `orientation_reliable` | bool | false when two different tilts fit almost equally well (tag seen head-on or far away): use the position, not the orientation |
| `corners` | float64[8] | corner pixels in the rectified image |

`TagDetectionArray.msg`: `std_msgs/Header header` + `TagDetection[] detections`.

## Install

Dependencies: `realsense2_camera`, `cv_bridge`, `tf2_ros`, `rqt_image_view`, OpenCV with `aruco` (OpenCV >= 4.1 for `DICT_APRILTAG_36h11` and `SOLVEPNP_IPPE_SQUARE`).

```bash
mkdir -p ~/t265_ws/src && cd ~/t265_ws/src
git clone https://github.com/YiduoL/t265_apriltag.git
cd ~/t265_ws && catkin_make
source devel/setup.bash
```

## Run

```bash
# the T265 driver is already running (with enable_fisheye1:=true)
roslaunch t265_apriltag t265_apriltag.launch

# nothing else is using the T265: also start its driver
roslaunch t265_apriltag t265_apriltag.launch camera:=true
```

Both start the detector and an `rqt_image_view` window on the debug image. Never use `camera:=true` while another program runs the T265: it can shut that driver down.

| arg | default | meaning |
|---|---|---|
| `tag_size` | 0.144 | edge of the **black square** in metres (36h11: 8 cells; e.g. 8 x 1.8 cm = 0.144) |
| `fov_deg` | 100 | horizontal FOV of the rectified image |
| `view` | true | open `rqt_image_view` |
| `camera` | false | also launch `rs_t265.launch` (only if no other program uses the T265) |
| `mount` | empty | camera position on the drone, see above |
| `tag_rot180` | false | true if the printed tag is an official AprilTag picture |

Over SSH, either `export DISPLAY=:0` first or pass `view:=false`.

Inspect the output:

```bash
rostopic echo /t265_apriltag/detections
rostopic hz /t265_apriltag/detections
rqt_graph
```

## Notes

- Only one program can open the T265 at a time; close `realsense-viewer` first.
- The T265 is end-of-life; librealsense 2.54+ dropped it, so stay on <= 2.53.1.
- On our Orin the T265 dropped off USB when the Wi-Fi antennas were close to the camera cable; moving them apart fixed it.

## License

MIT
