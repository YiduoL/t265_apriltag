# All tags seen in one image. header.stamp = image time, header.frame_id = camera optical frame
# (~detections: x right, y down, z forward) or drone body (~detections_body: x forward, y left, z up).
std_msgs/Header header
TagDetection[] detections
