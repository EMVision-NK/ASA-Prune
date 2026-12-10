from setuptools import find_namespace_packages, setup

packages = find_namespace_packages(include=["asa_prune", "lmms_eval", "lmms_eval.*"])
packages += find_namespace_packages("LLaVA-NeXT", include=["llava", "llava.*"])
packages += find_namespace_packages("ml-mobileclip-main", include=["mobileclip", "mobileclip.*"])

setup(
    name="asa_prune",
    version="0.1.0",
    python_requires=">=3.10",
    packages=[pkg for pkg in packages if "__pycache__" not in pkg.split(".")],
    license_files=["LICENSE", "LLaVA-NeXT/LICENSE", "lmms_eval/LICENSE",
                   "ml-mobileclip-main/LICENSE*", "ml-mobileclip-main/ACKNOWLEDGEMENTS",
                   "tools/LICENSE.FlashVID"],
    package_dir={"llava": "LLaVA-NeXT/llava", "mobileclip": "ml-mobileclip-main/mobileclip"},
    package_data={"": ["*.yaml", "_default_template_yaml"], "lmms_eval": ["LICENSE"]},
    install_requires=[
        "accelerate>=0.29", "av", "datasets>=2.21,<4", "decord", "evaluate",
        "hf-transfer", "jinja2", "loguru", "numpy<2", "open-clip-torch>=3.2,<4",
        "opencv-python", "pillow", "pytablewriter", "pyyaml",
        "sacrebleu", "sqlitedict", "tenacity",
        "torch>=2.1", "torchvision", "transformers>=4.46,<4.56",
    ],
)
