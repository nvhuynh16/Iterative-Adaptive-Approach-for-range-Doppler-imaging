"""
Setup configuration for the IAA Radar library.

A professional Python implementation of Iterative Adaptive Approach (IAA)
for range-Doppler radar imaging with comprehensive documentation and testing.
"""

from setuptools import setup, find_packages

# Read long description from README
def read_readme():
    try:
        with open("README.md", "r", encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return "Iterative Adaptive Approach (IAA) for Range-Doppler Radar Imaging"

# Read requirements from requirements.txt
def read_requirements():
    try:
        with open("requirements.txt", "r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip() and not line.startswith("#")]
    except FileNotFoundError:
        return [
            "numpy>=1.21.0",
            "scipy>=1.7.0",
            "matplotlib>=3.3.0",
        ]

setup(
    name="iaa-radar",
    version="1.0.0",
    author="Radar Signal Processing Experts",
    author_email="radar.experts@example.com",
    description="Professional implementation of Iterative Adaptive Approach for radar imaging",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/iaa-radar",
    project_urls={
        "Bug Tracker": "https://github.com/your-username/iaa-radar/issues",
        "Documentation": "https://github.com/your-username/iaa-radar/docs",
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    packages=find_packages(include=["iaa_radar", "iaa_radar.*"]),
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.910",
            "sphinx>=4.0",
            "sphinxcontrib-napoleon>=0.7",
        ],
        "plotting": [
            "matplotlib>=3.3.0",
            "seaborn>=0.11.0",
        ],
        "performance": [
            "numba>=0.54",
            "cython>=0.29",
        ],
    },
    entry_points={
        "console_scripts": [
            "iaa-demo=iaa_radar.examples.demo:main",
            "iaa-benchmark=iaa_radar.examples.benchmark:main",
        ],
    },
    include_package_data=True,
    package_data={
        "iaa_radar": [
            "examples/data/*.npz",
            "examples/configs/*.yaml",
        ],
    },
    keywords=[
        "radar",
        "signal processing",
        "iterative adaptive approach",
        "range-doppler imaging",
        "sparse signal processing",
        "spectral estimation",
        "array processing",
        "super-resolution",
    ],
    zip_safe=False,
)