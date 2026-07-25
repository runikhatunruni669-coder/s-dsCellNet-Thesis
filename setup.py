"""
setup.py — packaging script for s-dsCellNet.

Install locally (editable, for development):
    pip install -e .

Install directly from GitHub (once pushed):
    pip install git+https://github.com/runikhatunruni669-coder/s-dsCellNet-Thesis
"""

from pathlib import Path
from setuptools import setup, find_packages

ROOT = Path(__file__).parent

long_description = (ROOT / "README.md").read_text(encoding="utf-8")

requirements = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.strip().startswith("#")
]

setup(
    name="s-dscellnet",
    version="0.1.0",
    description=(
        "s-dsCellNet: A Spatiotemporal Framework for Cell-Cell "
        "Communication Network Inference in the Developing and "
        "Aging Brain Isocortex Using Spatial Transcriptomics"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Md. Jamil Hassan",
    license="MIT",
    url="https://github.com/runikhatunruni669-coder/s-dsCellNet-Thesis",
    packages=find_packages(include=["s_dscellnet", "s_dscellnet.*"]),
    install_requires=requirements,
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            "sdscellnet=s_dscellnet.pipeline:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Intended Audience :: Science/Research",
    ],
    include_package_data=True,
)
