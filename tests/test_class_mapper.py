"""Tests for dataset class mapping and explicit missing-class masks."""

import numpy as np
import pytest

from data_pipeline.class_mapper import ClassMapper


def test_bdd100k_missing_classes_and_mask():
    mapper = ClassMapper()
    bdd = mapper.get("bdd100k")
    assert bdd.map_label("pedestrian") == 0
    assert bdd.map_label("car") == 1
    assert bdd.map_label("dog") is None
    assert 6 in bdd.missing_classes  # Dog
    assert 7 in bdd.missing_classes  # Other Animal
    assert 8 in bdd.missing_classes  # Pole

    mask = bdd.loss_mask()
    assert mask.shape == (11,)
    assert mask.dtype == np.float32
    assert mask[0] == 1.0
    assert mask[6] == 0.0
    assert mask[8] == 0.0
    assert int(mask.sum()) == len(bdd.present_classes)


def test_coco_maps_animals_and_missing_pole():
    mapper = ClassMapper()
    coco = mapper.get("coco")
    assert coco.map_label("dog") == 6
    assert coco.map_label("cat") == 7
    assert coco.map_label("cow") == 7
    assert 8 in coco.missing_classes  # Pole
    assert coco.loss_mask()[6] == 1.0
    assert coco.loss_mask()[8] == 0.0


def test_custom_rearview_full_coverage():
    mapper = ClassMapper()
    custom = mapper.get("custom_rearview")
    assert custom.missing_classes == ()
    assert np.all(custom.loss_mask() == 1.0)


def test_unknown_dataset_raises_key_error():
    mapper = ClassMapper()
    with pytest.raises(KeyError):
        mapper.get("nonexistent_dataset")
