import os
import subprocess

from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable, OpaqueFunction, TimerAction
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def launch_setup(context, *args, **kwargs):
    pkg_description = get_package_share_directory("rbpodo_description")
    pkg_bringup     = get_package_share_directory("rbpodo_bringup")
    pkg_gazebo      = get_package_share_directory("rbpodo_gazebo")

    dual_model_path    = os.path.join(pkg_description, "robots", "rb3_dual.urdf.xacro")
    controllers_yaml   = os.path.join(pkg_bringup, "config", "controllers_dual.yaml")

    # GAZEBO_MODEL_PATH (사전 다운로드 모델 + rbpodo + rbpodo_gazebo models)
    gazebo_model_path = os.path.dirname(pkg_description)
    pkg_gazebo_models = os.path.join(pkg_gazebo, "models")
    # 소스 경로 fallback (Docker: /ros2_ws/src/rbpodo_gazebo/models)
    ws_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(pkg_gazebo))))
    src_gazebo_models = os.path.join(ws_root, "src", "rbpodo_gazebo", "models")
    src_gazebo_models = os.path.normpath(src_gazebo_models)
    model_paths = ["/opt/gazebo_models", gazebo_model_path, pkg_gazebo_models]
    if os.path.isdir(src_gazebo_models):
        model_paths.insert(1, src_gazebo_models)
    existing_model = os.environ.get("GAZEBO_MODEL_PATH", "")
    new_model_path = ":".join(model_paths) + (":" + existing_model if existing_model else "")

    # GAZEBO_PLUGIN_PATH — ros 플러그인 경로 명시
    ros_lib = "/opt/ros/humble/lib"
    existing_plugin = os.environ.get("GAZEBO_PLUGIN_PATH", "")
    new_plugin_path = ros_lib + (":" + existing_plugin if existing_plugin else "")

    # 두 로봇 합친 URDF 생성 (단일 플러그인, 네임스페이스 없음)
    urdf_str = subprocess.check_output([
        "xacro", dual_model_path,
        "robot2_x:=1.5",
        "robot2_y:=0.0",
        f"params_file:={controllers_yaml}",
    ]).decode("utf-8")

    # robot_state_publisher (두 로봇 모두 포함)
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{
            "robot_description": ParameterValue(urdf_str, value_type=str)
        }],
        output="screen",
    )

    # 단일 엔티티로 스폰 (world 로드 + 모델 다운로드 대기 90초)
    spawn = TimerAction(
        period=90.0,
        actions=[Node(
            package="gazebo_ros",
            executable="spawn_entity.py",
            arguments=[
                "-topic", "/robot_description",
                "-entity", "rb3_dual",
                "-x", "0", "-y", "0", "-z", "0",
            ],
            output="screen",
        )]
    )

    # 컨트롤러 로드 (스폰 후 대기)
    load_jsb = TimerAction(
        period=100.0,
        actions=[Node(
            package="controller_manager",
            executable="spawner",
            arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
            output="screen",
        )]
    )

    load_rb3_1_jtc = TimerAction(
        period=105.0,
        actions=[Node(
            package="controller_manager",
            executable="spawner",
            arguments=["rb3_1_joint_trajectory_controller", "--controller-manager", "/controller_manager"],
            output="screen",
        )]
    )

    load_rb3_2_jtc = TimerAction(
        period=105.0,
        actions=[Node(
            package="controller_manager",
            executable="spawner",
            arguments=["rb3_2_joint_trajectory_controller", "--controller-manager", "/controller_manager"],
            output="screen",
        )]
    )

    # rb3_rl.world: gazebo_ros_state 포함 → goal 마커 매 에피소드 이동
    world_file = os.path.join(pkg_gazebo, "worlds", "rb3_rl.world")

    gazebo = ExecuteProcess(
        cmd=[
            "gazebo", "--verbose",
            "-s", "/opt/ros/humble/lib/libgazebo_ros_init.so",
            "-s", "/opt/ros/humble/lib/libgazebo_ros_factory.so",
            world_file,
        ],
        output="screen",
        additional_env={
            "GAZEBO_MODEL_PATH": new_model_path,
            "GAZEBO_PLUGIN_PATH": new_plugin_path,
        },
    )

    return [
        SetEnvironmentVariable("GAZEBO_MODEL_PATH", new_model_path),
        gazebo,
        rsp,
        spawn,
        load_jsb,
        load_rb3_1_jtc,
        load_rb3_2_jtc,
    ]


def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(function=launch_setup),
    ])
