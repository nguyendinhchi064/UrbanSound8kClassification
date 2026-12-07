import json

import numpy as np
import pandas as pd
import pytest

from src import features
from src.data_loader import INPUT_SHAPE


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    """30 clips over the ten folds; each 'spectrogram' is filled with its row number / 100."""
    rows = [dict(slice_file_name=f"{i}.wav", fsID=i, start=0.0, end=4.0, salience=1,
                 fold=i % 10 + 1, classID=i % 10, **{"class": f"c{i % 10}"}) for i in range(30)]
    root = tmp_path / "dataset"
    root.mkdir()
    pd.DataFrame(rows).to_csv(root / "UrbanSound8K.csv", index=False)

    def fake_load_sample(row, dataset_path=None):
        value = int(row["slice_file_name"].split(".")[0]) / 100
        return np.full(INPUT_SHAPE, value, dtype=np.float32), int(row["classID"])

    monkeypatch.setattr(features, "load_sample", fake_load_sample)
    return root, tmp_path / "features"


def test_cache_round_trip(fake_dataset):
    root, out = fake_dataset
    features.build_feature_cache(root, out, workers=1)
    X, index = features.load_feature_cache(out)
    assert X.shape == (30, *INPUT_SHAPE[:2]) and X.dtype == np.float32
    assert np.allclose(X[:, 0, 0], index.slice_file_name.str[:-4].astype(int) / 100)
    assert list(index.columns) == features.INDEX_COLUMNS


def test_existing_cache_is_kept(fake_dataset):
    root, out = fake_dataset
    features.build_feature_cache(root, out, workers=1)
    with pytest.raises(FileExistsError):
        features.build_feature_cache(root, out, workers=1)
    features.build_feature_cache(root, out, workers=1, overwrite=True)


def test_incomplete_cache(fake_dataset):
    root, out = fake_dataset
    features.build_feature_cache(root, out, workers=1)
    (out / features.INFO_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="prepare_features"):
        features.load_feature_cache(out)


def test_settings_changed(fake_dataset):
    root, out = fake_dataset
    features.build_feature_cache(root, out, workers=1)
    info = json.loads((out / features.INFO_FILE).read_text())
    info["n_mels"] = 64
    (out / features.INFO_FILE).write_text(json.dumps(info))
    with pytest.raises(ValueError, match="n_mels"):
        features.load_feature_cache(out)


def test_torch_dataset(fake_dataset):
    torch = pytest.importorskip("torch")
    import pickle
    from src.datasets import SpectrogramDataset, make_dataloaders

    root, out = fake_dataset
    features.build_feature_cache(root, out, workers=1)
    sizes = {s: len(SpectrogramDataset(s, out)) for s in ("train", "validation", "test")}
    assert sizes == {"train": 24, "validation": 3, "test": 3}

    dataset = SpectrogramDataset("validation", out)
    x, y = dataset[0]
    assert x.shape == (1, *INPUT_SHAPE[:2]) and x.dtype == torch.float32 and y.dtype == torch.int64
    assert pickle.loads(pickle.dumps(dataset))._features is None

    batch_x, batch_y = next(iter(make_dataloaders(batch_size=4, features_dir=out)["train"]))
    assert batch_x.shape == (4, 1, *INPUT_SHAPE[:2]) and batch_y.shape == (4,)
