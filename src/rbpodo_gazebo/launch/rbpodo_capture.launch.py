from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    bringup_dir = get_package_share_directory('rbpodo_bringup')

    robot_ip = LaunchConfiguration('robot_ip')

    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_ip',
            default_value='192.168.1.111',
            description='IP address of the robot'
        ),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, 'launch', 'rbpodo_multi.launch.py')
            ),
            launch_arguments={
                'namespace': 'robot1',
                'robot_ip': robot_ip,
                'load_controller': 'false'
            }.items()
        )
    ])
