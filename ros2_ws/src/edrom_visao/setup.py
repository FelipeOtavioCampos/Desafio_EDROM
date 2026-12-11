import os
from glob import glob

from setuptools import find_packages, setup

package_name = "edrom_visao"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Seu Nome",
    maintainer_email="seu@email.com",
    description="Desafio EDROM (Visão)",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "video_publisher_node = edrom_visao.video_publisher_node:main",
            "detector_node = edrom_visao.detector_node:main",
            "segmentation_node = edrom_visao.segmentation_node:main",
            "distance_node = edrom_visao.distance_node:main",
        ],
    },
)
