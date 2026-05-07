from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'rbpodo_gazebo'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        # 패키지 인덱스 등록
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),

        # package.xml 설치
        ('share/' + package_name, ['package.xml']),

        # launch 파일 설치 (이게 핵심)
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),

        # world 파일 설치
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.world')),

        # Gazebo 모델 (테이블 등)
        (os.path.join('share', package_name, 'models', 'table_1'),
            glob('models/table_1/model.config') + glob('models/table_1/model.sdf')),
        (os.path.join('share', package_name, 'models', 'table_1', 'meshes'),
            glob('models/table_1/meshes/*')),
        (os.path.join('share', package_name, 'models', 'table_2'),
            glob('models/table_2/model.config') + glob('models/table_2/model.sdf')),
        (os.path.join('share', package_name, 'models', 'table_2', 'meshes'),
            glob('models/table_2/meshes/*')),
        (os.path.join('share', package_name, 'models', 'box'),
            glob('models/box/model.config') + glob('models/box/model.sdf')),
        (os.path.join('share', package_name, 'models', 'box', 'meshes'),
            glob('models/box/meshes/*')),
        (os.path.join('share', package_name, 'models', 'thong'),
            glob('models/thong/model.config') + glob('models/thong/model.sdf')),
        (os.path.join('share', package_name, 'models', 'thong', 'meshes'),
            glob('models/thong/meshes/*')),
        (os.path.join('share', package_name, 'models', 'y_4'),
            glob('models/y_4/model.config') + glob('models/y_4/model.sdf')),
        (os.path.join('share', package_name, 'models', 'y_4', 'meshes'),
            glob('models/y_4/meshes/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robotpc',
    maintainer_email='robotpc@todo.todo',
    description='RB Podo Gazebo launch package',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)
