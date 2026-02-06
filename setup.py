from setuptools import setup, find_packages

setup(
    name="general_approximator",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "torch>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
    ],
    entry_points={
        "console_scripts": [
            "general-approximator=general_approximator.cli:main",
        ],
    },
    author="",
    description="A basic machine learning tool for approximating outputs from JSON datasets",
    python_requires=">=3.10",
)
