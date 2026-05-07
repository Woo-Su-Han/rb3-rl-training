import os
import re
import subprocess

from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable, OpaqueFunction, TimerAction
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory

# HOME_Q = [0.0, 0.0, -0.79, 0.0, -2.36, 0.0] rad
# 컨트롤러 로드 직후 이 자세로 유지 명령을 보내 학습 시작 전 로봇이 안정된 자세를 유지하게 함
_HOME_Q_TOPIC_CMD = (
    '{joint_names: [rb3_1_base, rb3_1_shoulder, rb3_1_elbow,'
    ' rb3_1_wrist1, rb3_1_wrist2, rb3_1_wrist3],'
    ' points: [{positions: [0.0, 0.0, -0.79, 0.0, -2.36, 0.0],'
    ' time_from_start: {sec: 2, nanosec: 0}}]}'
)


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

    # Docker bind mount된 source xacro를 우선 사용해야 gripper/weatherstrip visual 수정이
    # colcon rebuild 없이 Gazebo 재시작만으로 반영된다.
    src_dual_model_path = "/ros2_ws/src/rbpodo_ros2/rbpodo_description/robots/rb3_dual.urdf.xacro"
    if os.path.isfile(src_dual_model_path):
        dual_model_path = src_dual_model_path

    # XY 선형 스테이지 포함 URDF 생성
    # stage_x=-0.3:      x스테이지 world 원점 오프셋 (x방향)
    # stage_y=0.0:       x스테이지는 world y=0에 고정
    # stage_y_init=-0.15: y선형모터 joint origin 오프셋 → y스테이지가 world y=-0.15에서 시작
    # → robot1(-0.098, -0.15, ~0.297), robot2(-0.548, -0.15, ~0.295)
    urdf_str = subprocess.check_output([
        "xacro", dual_model_path,
        "stage_x:=-0.3",
        "stage_y:=0.0",
        "stage_y_init:=-0.15",
        "robot1_z:= 0.002",
        "robot2_z:= 0.0021",
        f"params_file:={controllers_yaml}",
    ]).decode("utf-8")

    # gazebo_ros2_control 은 --param robot_description:=<xml> 방식으로
    # controller_manager를 시작하는데, XML 선언문(<?xml?>)과 주석이 길면
    # rcl 파라미터 파서가 실패함 → 제거해서 크기 축소
    urdf_str = re.sub(r'<\?xml[^?]*\?>', '', urdf_str, count=1)
    urdf_str = re.sub(r'<!--.*?-->', '', urdf_str, flags=re.DOTALL)
    urdf_str = urdf_str.strip()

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

    # 컨트롤러 로드 — 스폰(90s) 후 1초 내 로드해야 로봇 무너짐 방지
    # gazebo_ros2_control 플러그인은 spawn_entity 완료 직후 controller_manager 준비됨
    load_jsb = TimerAction(
        period=91.0,
        actions=[Node(
            package="controller_manager",
            executable="spawner",
            arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
            output="screen",
        )]
    )

    load_rb3_1_jtc = TimerAction(
        period=92.0,
        actions=[Node(
            package="controller_manager",
            executable="spawner",
            arguments=["rb3_1_joint_trajectory_controller", "--controller-manager", "/controller_manager"],
            output="screen",
        )]
    )

    load_rb3_2_jtc = TimerAction(
        period=93.0,  # rb3_1_jtc 초기화 완료 후 로드 (동시 로드 시 경쟁 방지)
        actions=[Node(
            package="controller_manager",
            executable="spawner",
            arguments=["rb3_2_joint_trajectory_controller", "--controller-manager", "/controller_manager"],
            output="screen",
        )]
    )

    load_xy_stage = TimerAction(
        period=94.0,
        actions=[Node(
            package="controller_manager",
            executable="spawner",
            arguments=["xy_stage_controller", "--controller-manager", "/controller_manager"],
            output="screen",
        )]
    )

    # 모든 컨트롤러 로드 완료 후 rb3_1 을 HOME_Q 자세로 고정
    # (컨트롤러는 목표 없이 활성화되면 0위치를 유지하려 해 로봇이 움직임 → 방지)
    send_home_q = TimerAction(
        period=97.0,
        actions=[ExecuteProcess(
            cmd=[
                "ros2", "topic", "pub", "--once",
                "/rb3_1_joint_trajectory_controller/joint_trajectory",
                "trajectory_msgs/msg/JointTrajectory",
                _HOME_Q_TOPIC_CMD,
            ],
            output="screen",
        )]
    )

    # rb3_rl.world: gazebo_ros_state 포함 → goal 마커 매 에피소드 이동
    world_file = os.path.join(pkg_gazebo, "worlds", "rb3_rl.world")

    # GAZEBO_HEADLESS=true 이면 gzserver(GUI 없음), 아니면 gazebo(GUI 포함)
    use_headless = os.environ.get("GAZEBO_HEADLESS", "false").lower() == "true"
    gazebo_bin   = "gzserver" if use_headless else "gazebo"

    gazebo = ExecuteProcess(
        cmd=[
            gazebo_bin, "--verbose",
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
        load_xy_stage,
        send_home_q,
    ]


def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(function=launch_setup),
    ])
