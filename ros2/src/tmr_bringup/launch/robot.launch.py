
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    status_node = Node(
        package='tmr_robot',
        executable='tmr_status',
        name='tmr_status',
        output='screen'
    )

    base_node = Node(
        package='tmr_base',
        executable='base_controller',
        name='tmr_base_controller',
        output='screen',
        parameters=[{
            'track_center_distance': 0.41,
            'max_track_speed': 0.50,
            'max_acceleration': 0.30,
            'command_timeout': 0.50
        }]
    )

    return LaunchDescription([
        status_node,
        base_node
    ])
