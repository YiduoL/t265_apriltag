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
| `tag_size` | 0.3008 | edge of the **black square** in metres. 36h11: 8 of the 10 cells, so a tag that is 37.6 cm with its white border has 0.8 x 0.376 = 0.3008 |
| `tag_ids` | 0 | only these ids are reported, e.g. `0` or `0,3`; `all` = every id. Every reported tag is taken to have `tag_size`, so a tag of another size in view must be left out: its distance would be wrong |
| `detector` | cpu | `cuda`: find the tags on a Jetson's GPU, about 30 detections per second instead of 7. Run `gpu/build.sh` once on that Jetson first (it downloads NVIDIA's cuAprilTags library into `gpu/third_party`); without the library the node says so and uses the CPU |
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

## What it costs: `resource_monitor_node.py`

Writes one row a second into `~/resource_log/resources_<time>_<label>.csv`: CPU in use (all cores and each one), CPU clock, GPU load and clock, memory, swap, temperatures; CPU and memory of chosen programs; the busiest programs; and for chosen topics the rate, the longest gap and how old the messages are on arrival. The same row goes out as JSON on `/resource_monitor/status`. Stopped with Ctrl-C it prints the mean and the largest value of every column and saves that next to the CSV.

```bash
roslaunch t265_apriltag resource_monitor.launch label:=gpu
roslaunch t265_apriltag resource_monitor.launch label:=cpu processes:=tag_detector_node,mavros_node,my_policy topics:=/camera/odom/sample,/my_policy/command
```

To compare two detectors, run it once with each while everything else runs as in flight, and compare the two summaries. `processes` counts a program if the text is in its command line (100 = one core); `topics` must not be image topics, every message is received. The node itself takes about 9 % of one core, shown in the column `this_monitor_cpu`. Power is left out where the board's sensor needs root.

Measured on the drone's Jetson Orin Nano (L4T 35.5), one 0.30 m tag at 1.1 m, nothing else changed:

| | `detector:=cpu` | `detector:=cuda` |
|---|---|---|
| detections per second | 6.5 | 30 |
| image to output | not measured | 49 ms (worst 78) |
| CPU of the node (100 = one core) | 111 | 30 to 55 |
| GPU load | 0 % | 45 % |
| T265 odometry / mavros odometry | 200 Hz / 25 Hz | 200 Hz / 25 Hz |

## Notes

- Only one program can open the T265 at a time; close `realsense-viewer` first.
- The T265 is end-of-life; librealsense 2.54+ dropped it, so stay on <= 2.53.1.
- On our Orin the T265 dropped off USB when the Wi-Fi antennas were close to the camera cable; moving them apart fixed it.

## License

MIT
