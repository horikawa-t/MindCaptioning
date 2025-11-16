from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="mindcaptioning-python",
    version="1.0.0",
    author="MindCaptioning Team",
    description="Full Python implementation of MindCaptioning: brain activity to text generation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/mindcaptioning-python",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "License :: OSI Approved :: MIT License",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "mindcap-encode=scripts.run_encoding:main",
            "mindcap-decode=scripts.run_decoding:main",
            "mindcap-generate=scripts.run_text_generation:main",
            "mindcap-full=scripts.run_full_pipeline:main",
        ],
    },
)
