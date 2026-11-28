"""Tests for dataset loading and stratified splitting."""

from collections import Counter

from PIL import Image

from src.data.dataset import DEFAULT_CLASSES, build_dataloaders


def test_dataloaders_shapes(tiny_dataset):
    train, val, test = build_dataloaders(
        root=tiny_dataset,
        classes=DEFAULT_CLASSES,
        image_size=64,
        batch_size=4,
        num_workers=0,
    )
    x, y = next(iter(train))
    assert x.shape[1:] == (1, 64, 64)
    assert y.dtype.is_floating_point is False


def test_split_is_stratified(tiny_dataset):
    train, val, test = build_dataloaders(
        root=tiny_dataset,
        classes=DEFAULT_CLASSES,
        image_size=64,
        batch_size=4,
        num_workers=0,
    )
    # every class must appear in every split
    for loader in (train, val, test):
        labels = [y for _, ys in loader for y in ys.tolist()]
        counts = Counter(labels)
        assert set(counts.keys()) == set(range(len(DEFAULT_CLASSES))), counts


def test_split_ratio_is_70_15_15(tmp_path):
    n_per_class = 20
    for cls in DEFAULT_CLASSES:
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(n_per_class):
            Image.new("L", (32, 32), color=i * 10).save(cls_dir / f"{i:04d}.png")

    train, val, test = build_dataloaders(
        root=tmp_path,
        classes=DEFAULT_CLASSES,
        image_size=32,
        batch_size=4,
        num_workers=0,
    )
    sizes = [len(loader.dataset) for loader in (train, val, test)]
    total = sum(sizes)
    assert total == n_per_class * len(DEFAULT_CLASSES)

    for size, expected in zip(sizes, (0.70, 0.15, 0.15), strict=True):
        assert abs(size / total - expected) <= 0.02, sizes

    # class balance: every class has the same number of images in each split
    for loader in (train, val, test):
        counts = Counter(label for _, label in loader.dataset.samples)
        assert len(set(counts.values())) == 1, counts
