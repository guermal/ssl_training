import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()


setuptools.setup(
    name="algorithmes",
    version="0.0.1",
    author="veesion",
    author_email="",
    description="SSL Pretraining Algorithms",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="",
    packages=setuptools.find_packages(),
    classifiers=[],
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "numpy>=1.24.0",
        "Pillow>=9.5.0",
        "opencv-python-headless>=4.8.0.76",
        "tqdm>=4.66.0",
        "einops>=0.7.0",
        "boto3>=1.28.0",
        "open_clip_torch>=3.2.0",
        "ftfy>=6.1.1",
        "regex>=2023.6.3",
        "huggingface-hub>=0.19.0",
        "safetensors>=0.4.2",
        "timm>=1.0.17",
        "tensorboard>=2.14.0",
        "wandb>=0.16.0",
        "mpi4py>=3.1.0",
    ],
)
