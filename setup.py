from setuptools import setup, find_packages

setup(
    name="TightPy",
    version="0.1.0",
    description="Librairie de modélisation Tight-Binding pour cristaux 2D",
    author="Swann DAGANAUD",
    url="https://github.com/daganaus/TightPy",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.20",
        "scipy>=1.7",
        "matplotlib>=3.5",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Physics",
    ],
)
