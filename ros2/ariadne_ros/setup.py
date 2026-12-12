from glob import glob

from setuptools import setup

package_name = "ariadne_ros"

setup(
    name=package_name,
    version="0.3.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mustafa R. Khan",
    maintainer_email="mustafarkhan@users.noreply.github.com",
    description="Ariadne GNSS-free odometry and return-to-entry",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "odometry = ariadne_ros.odometry_node:main",
            "link_return = ariadne_ros.return_node:main",
        ],
    },
)
