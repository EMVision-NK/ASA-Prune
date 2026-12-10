from .siglip_encoder import SigLipVisionTower


def build_vision_tower(vision_tower_cfg, **kwargs):
    name = getattr(vision_tower_cfg, "mm_vision_tower", None) or vision_tower_cfg.vision_tower
    return SigLipVisionTower(name, vision_tower_cfg=vision_tower_cfg, **kwargs)
