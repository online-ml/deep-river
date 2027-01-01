import pandas as pd
import pytest
import torch

from deep_river import anomaly, regression


@pytest.mark.parametrize("task", ["regression", "anomaly"])
def test_forward_mode_after_prediction(task):
    modes = []
    dropout = torch.nn.Dropout()
    dropout.register_forward_pre_hook(
        lambda layer, inputs: modes.append(layer.training)
    )
    x = {"a": 1.0, "b": 2.0}
    if task == "anomaly":
        detector = anomaly.Autoencoder(
            module=torch.nn.Sequential(torch.nn.Linear(2, 2), dropout)
        )
        detector.score_one(x)
        detector.learn_one(x)
    else:
        model = regression.Regressor(
            module=torch.nn.Sequential(dropout, torch.nn.Linear(2, 1)),
            loss_fn="mse",
            optimizer_fn="sgd",
        )
        model.predict_one(x)
        model.learn_one(x, 1.0)
    assert modes == [False, True]


def test_batch_norm_updates_only_on_learn_many():
    norm = torch.nn.BatchNorm1d(2)
    model = regression.Regressor(
        module=torch.nn.Sequential(torch.nn.Linear(2, 2), norm, torch.nn.Linear(2, 1)),
        loss_fn="mse",
        optimizer_fn="sgd",
    )
    X = pd.DataFrame([{"a": 1.0, "b": 2.0}, {"a": 2.0, "b": 1.0}])
    model.predict_many(X)
    assert norm.num_batches_tracked.item() == 0
    model.learn_many(X, pd.Series([1.0, 2.0]))
    assert norm.num_batches_tracked.item() == 1
