"""Setup configuration for RunTheNumbers package."""

from setuptools import setup, find_packages

setup(
    name="run_the_numbers",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.8",
    author="RunTheNumbers Team",
    description="A numerical computation and statistical analysis library",
    long_description=open("README.md").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
)
