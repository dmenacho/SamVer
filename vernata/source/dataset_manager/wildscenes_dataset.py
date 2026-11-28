import os
import pathlib
import re

import numpy as np
from dataset_manager.default import DefaultWebDataset
from overrides import EnforceOverrides, override
from vernata_utils.core import Registry, get_logger
from vernata_utils.data.core import group_values_by_key
from vernata_utils.data.rigid_body_transforms import transform_points

registry = Registry()
logger = get_logger(__file__)

CATEGORY_NAME = "dataset"


@registry.register(category=CATEGORY_NAME, name="wildscenes")
class WildScenesWebDataset(DefaultWebDataset, EnforceOverrides):
    """WildScenes (opt3d split) WebDataset shards.

    Shard layout (produced offline with SAM2/SAM3 + AnyUp):
        <data_root>/{train,val,test}/<SEQ>_<NNNNN>.tar
        <data_root>/wildscenes_processed_index.txt  ("train/K-03_00020.tar/K-03_1639439511-824017688")
    Sample keys: "<SEQ>_<sec>-<nsec>", e.g. "K-03_1639439511-824017688".
    Per sample: coord, normal, pose, segment (13 opt3d classes), and the sparse
    color / point_features defined only on the camera-visible points has_color_index.
    """

    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "has_color_index",
        "segment",
        "pose",
    ]
    _index_name = "wildscenes_processed_index"

    # "K-03_00020.tar" -> scene "K-03"
    SCENE_FROM_TAR_PATTERN = re.compile(r"^(?P<scene>.+)_\d+\.tar$")
    # uid "K-03_00020-K-03_1639439511-824017688" -> tar "K-03_00020", scene "K-03"
    TAR_FROM_UID_PATTERN = re.compile(r"^(?P<tar>(?P<scene>.+?)_\d+)-")

    @property
    @override
    def _split_name(self):
        if self.split in ["train", "val", "test"]:
            return self.split
        raise ValueError(f"Unknown split {self.split}.")

    @override
    def _build_urls_and_set_size(self) -> tuple[list[str], list[str]]:
        index_path = os.path.join(self.data_root, f"{self._index_name}.txt")
        with open(index_path, "r") as index_file:
            index_entries = [l.strip() for l in index_file.readlines() if l.strip()]
        split_index_entries = [
            e for e in index_entries if e.startswith(f"{self._split_name}/")
        ]
        self.dataset_size = len(split_index_entries)
        unique_tar_files = {f"{pathlib.Path(e).parent}" for e in split_index_entries}
        tar_paths = [os.path.join(self.data_root, t) for t in sorted(unique_tar_files)]
        return tar_paths, split_index_entries

    @classmethod
    def _scene_from_tar_name(cls, tar_name: str) -> str:
        match = cls.SCENE_FROM_TAR_PATTERN.match(tar_name)
        if match:
            return match.group("scene")
        raise ValueError(f"Filename {tar_name} does not match WildScenes format")

    @staticmethod
    @override
    def _scene_name_from_sample(sample: dict) -> str:
        return WildScenesWebDataset._scene_from_tar_name(
            os.path.basename(sample["__url__"])
        )

    @staticmethod
    @override
    def _scene_name_from_uid(uid: str) -> str:
        match = WildScenesWebDataset.TAR_FROM_UID_PATTERN.match(uid)
        if match:
            return match.group("scene")
        raise ValueError(f"UID {uid} does not match WildScenes format")

    @staticmethod
    @override
    def _scene_name_from_index_entry(index_entry: str) -> str:
        tar_part = next(
            (p for p in reversed(index_entry.split("/")) if p.endswith(".tar")), None
        )
        if tar_part is None:
            raise ValueError(f"Could not find .tar file in index entry: {index_entry}")
        return WildScenesWebDataset._scene_from_tar_name(tar_part)

    @staticmethod
    def _tar_name_from_sample(sample: dict) -> str:
        return os.path.splitext(os.path.basename(sample["__url__"]))[0]

    @staticmethod
    def _tar_name_from_uid(uid: str) -> str:
        match = WildScenesWebDataset.TAR_FROM_UID_PATTERN.match(uid)
        if match:
            return match.group("tar")
        raise ValueError(f"UID {uid} does not match WildScenes format")

    @staticmethod
    @override
    def _unique_name(sample: dict) -> str:
        tar_name = WildScenesWebDataset._tar_name_from_sample(sample)
        return f"{tar_name}-{sample['__key__']}"

    @override
    def _combination_keys(self, reference_index: int) -> dict:
        concat_keys = ["coord", "color", "normal", "pose", "segment"]
        index_keys = {"has_color_index": "coord"}
        name_keys = ["scene", "uid", "name", "split", "__key__", "index_valid_keys"]
        return dict(
            concat_keys=concat_keys,
            index_keys=index_keys,
            name_keys={key: reference_index for key in name_keys},
        )

    @override
    def _combine_points_fn(
        self, samples: list[dict], reference_index: int
    ) -> dict[str, np.ndarray]:
        # Only used if combine.num_samples > 1 (default config uses single scans)
        samples_grouped = group_values_by_key(samples, list(samples[0].keys()))
        reference_base_tform_world = np.linalg.inv(samples[reference_index]["pose"])
        reference_base_tform_bases = [
            reference_base_tform_world @ world_tform_base
            for world_tform_base in samples_grouped["pose"]
        ]
        combined = {
            "coord": np.vstack(
                [
                    transform_points(T, points)
                    for T, points in zip(
                        reference_base_tform_bases, samples_grouped["coord"]
                    )
                ]
            )
        }
        if "normal" in samples_grouped:
            combined["normal"] = np.vstack(
                [
                    (T[:3, :3] @ normal.T).T
                    for T, normal in zip(
                        reference_base_tform_bases, samples_grouped["normal"]
                    )
                ]
            )
        return combined

    @classmethod
    @override(check_signature=False)
    def n_unique_scenes(cls, num_scenes: int, *args, **kwargs) -> "WildScenesWebDataset":
        def url_filter_function(urls: list[str]) -> list[str]:
            filtered_urls, seen = [], set()
            for url in urls:
                scene_name = cls._scene_name_from_sample({"__url__": url})
                if scene_name not in seen:
                    seen.add(scene_name)
                    filtered_urls.append(url)
                if len(seen) >= num_scenes:
                    break
            return filtered_urls

        def scene_name_from_sample_function(sample: dict) -> str:
            return cls._scene_name_from_uid(sample["uid"])

        return super()._n_unique_scenes(
            url_filter_function=url_filter_function,
            scene_name_from_sample_function=scene_name_from_sample_function,
            num_scenes=num_scenes,
            *args,
            **kwargs,
        )

    @classmethod
    @override(check_signature=False)
    def select_samples(cls, select_ids: set[int], *args, **kwargs) -> "WildScenesWebDataset":
        def url_filter_function(urls: list[str]) -> list[str]:
            select_tar_names = {cls._tar_name_from_uid(uid) for uid in select_ids}
            return [
                url
                for url in urls
                if cls._tar_name_from_sample({"__url__": url}) in select_tar_names
            ]

        def get_id_function(data_dict: dict) -> str:
            return data_dict["uid"]

        return super()._select_samples(
            get_id_function=get_id_function,
            url_filter_function=url_filter_function,
            select_ids=select_ids,
            *args,
            **kwargs,
        )


@registry.register(category=CATEGORY_NAME, name="wildscenes_sam3")
class WildScenesSam3WebDataset(WildScenesWebDataset, EnforceOverrides):
    """WildScenes + per-point SAM3/AnyUp features (point_features, sparse on has_color_index)."""

    VALID_ASSETS = WildScenesWebDataset.VALID_ASSETS + ["point_features"]

    @override
    def _combination_keys(self, reference_index: int) -> dict:
        keys = super()._combination_keys(reference_index)
        keys["concat_keys"] = keys["concat_keys"] + ["point_features"]
        return keys
