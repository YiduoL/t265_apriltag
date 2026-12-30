cmake_minimum_required(VERSION 3.0.2)
project(t265_apriltag)

find_package(catkin REQUIRED COMPONENTS message_generation std_msgs geometry_msgs)

add_message_files(FILES TagDetection.msg TagDetectionArray.msg)
generate_messages(DEPENDENCIES std_msgs geometry_msgs)

catkin_package(CATKIN_DEPENDS message_runtime std_msgs geometry_msgs)

catkin_install_python(PROGRAMS scripts/tag_detector_node.py scripts/resource_monitor_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
