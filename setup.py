from setuptools import setup, find_packages


def load_requirements(filename="requirements.txt"):
    with open(filename) as f:
        return [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]


setup(
    name="photo_ranker",
    version="0.1.0",
    description="Photo clustering and ranking pipeline",
    author="Ctech",
    packages=find_packages(),
    install_requires=load_requirements(),
    python_requires=">=3.9",
)