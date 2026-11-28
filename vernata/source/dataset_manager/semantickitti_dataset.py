from dataset_manager.wildscenes_dataset import (
    WildScenesSam3WebDataset,
    WildScenesWebDataset,
)
from overrides import EnforceOverrides
from vernata_utils.core import Registry

registry = Registry()

CATEGORY_NAME = "dataset"


@registry.register(category=CATEGORY_NAME, name="semantickitti")
class SemanticKittiWebDataset(WildScenesWebDataset, EnforceOverrides):
    """SemanticKITTI WebDataset shards (19 classes; train seqs 00-07,09,10 / val seq 08).

    Same shard layout as the WildScenes shards (produced offline with SAM2/SAM3 + AnyUp):
        <data_root>/{train,val}/<SEQ>_<NNNNN>.tar
        <data_root>/semantickitti_processed_index.txt  ("train/00_00000.tar/00_000000")
    Sample keys: "<SEQ>_<frame>", e.g. "00_000000". Clouds are voxelized (0.1 m) single
    scans in the LiDAR frame; color / point_features are defined only on the points
    visible in the front camera (image_2), given by has_color_index.
    """

    _index_name = "semantickitti_processed_index"


@registry.register(category=CATEGORY_NAME, name="semantickitti_sam3")
class SemanticKittiSam3WebDataset(WildScenesSam3WebDataset, EnforceOverrides):
    """SemanticKITTI + per-point SAM3/AnyUp features (point_features, sparse on has_color_index)."""

    _index_name = "semantickitti_processed_index"
