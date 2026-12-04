cmake_minimum_required(VERSION 3.8)
project(ur3e_moveit_config)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

# UR3e Motion Controller + Live Collision Monitor
install(PROGRAMS
  scripts/ur3e_motion.py
  scripts/ur3e_collision_monitor.py
  DESTINATION lib/${PROJECT_NAME}
)


install(PROGRAMS
  scripts/ur3e_pick_place.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
