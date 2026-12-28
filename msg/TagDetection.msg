# One detected AprilTag.
int32 id                        # tag id in the 36h11 family
float64 size                    # black-square edge length used for PnP (m)
float64 distance                # |translation| camera -> tag centre (m)
geometry_msgs/Pose pose         # tag pose in the camera optical frame (x right, y down, z forward)
bool orientation_reliable       # false: two different tilts fit almost equally well, do not use pose.orientation
float64[8] corners              # 4 corner pixels in the rectified image: x0 y0 x1 y1 x2 y2 x3 y3
