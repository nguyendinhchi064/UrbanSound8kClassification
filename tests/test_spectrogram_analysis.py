import numpy as np
import pandas as pd
import pytest

from src import spectrogram_analysis as sa


def make_index(n_per_class=12):
    rows = []
    for i in range(10 * n_per_class):
        c = i % 10
        rows.append(dict(slice_file_name=f"{i}.wav", fsID=i, start=0.0, end=4.0 if i % 3 else 1.5,
                         fold=i % 10 + 1 if i % 10 < 8 else (i // 10) % 10 + 1, classID=c, **{"class": f"c{c}"}))
    return pd.DataFrame(rows)


def test_unit_range():
    out = sa.to_unit_range(np.array([-120.0, -80.0, -40.0, 0.0]))
    assert np.allclose(out, [0, 0, 0.5, 1]) and out.dtype == np.float32


def test_representation_table():
    table = sa.representation_table({"STFT": np.zeros((1025, 173)), "Log-Mel": np.zeros((128, 173))})
    assert table.loc["STFT", "size vs Log-Mel"] == 8.0
    assert table.loc["Log-Mel", "values per clip"] == 128 * 173


def test_content_frames_and_durations():
    index = make_index()
    frames = sa.content_frames(index)
    assert frames.max() == sa.TOTAL_FRAMES == 173
    assert frames[index.end == 1.5].unique().tolist() == [1 + int(1.5 * 22050 // 512)]
    table = sa.duration_table(index)
    assert table["clips"].sum() == len(index)
    assert 0 < table["share_shorter_than_4s"].mean() < 1


def test_sample_rows():
    index = make_index()
    rows = sa.sample_rows(index, "train", per_class=3)
    assert rows.groupby("classID").size().max() <= 3
    assert rows.fold.isin(range(1, 9)).all()


def test_class_means():
    index = make_index()
    features = np.stack([np.full((4, 5), c, dtype=np.float32) for c in index.classID])
    means = sa.class_means(features, index, "train")
    assert means.shape == (10, 4, 5)
    assert np.allclose(means[:, 0, 0], np.arange(10))


def test_compare_on_separable_data(monkeypatch):
    rng = np.random.default_rng(0)
    monkeypatch.setattr(sa, "get_dataset_path", lambda path=None: path)
    monkeypatch.setattr(sa, "audio_file", lambda row, root: str(row["classID"]))
    monkeypatch.setattr(sa, "preprocess_audio", lambda path: int(path))

    def spectrogram(bins):
        def make(c):
            spec = rng.normal(-60, 5, (bins, 173))
            spec[c * bins // 10:(c + 1) * bins // 10] += 40
            return spec.clip(-80, 0)
        return make

    monkeypatch.setattr(sa, "generate_stft", spectrogram(1025))
    monkeypatch.setattr(sa, "generate_log_mel", spectrogram(128))

    index = make_index()
    train, y_train = sa.summary_features(sa.sample_rows(index, "train"), "unused")
    val, y_val = sa.summary_features(sa.sample_rows(index, "validation"), "unused")
    assert train["STFT"].shape[1] == 2 * 1025 and train["Log-Mel"].shape[1] == 2 * 128
    result = sa.compare_representations(train, y_train, val, y_val)
    assert list(result.index) == ["STFT", "Log-Mel"]
    assert (result["validation accuracy"] > 0.9).all()
