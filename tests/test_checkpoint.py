import pickle
import warnings
from importlib.metadata import version

import pytest
import torch

from deep_river import classification, regression
from deep_river.utils.estimator_checks import _assert_persisted_value


class TinyNet(torch.nn.Sequential):
    def __init__(self):
        super().__init__(torch.nn.Linear(2, 1))


@pytest.fixture
def model():
    estimator = regression.Regressor(
        module=TinyNet(), loss_fn="mse", optimizer_fn="adam"
    )
    estimator.learn_one({"a": 1.0, "b": 2.0}, 3.0)
    return estimator


def legacy_state(model):
    return {
        "estimator_class": f"{type(model).__module__}.{type(model).__name__}",
        "init_params": model._get_all_init_params(),
        "model_state_dict": model.module.state_dict(),
        "optimizer_state_dict": model.optimizer.state_dict(),
        "runtime_state": model._get_runtime_state(),
    }


@pytest.mark.parametrize("layout", ["current", "unversioned", "legacy"])
def test_checkpoint_continues_training(model, tmp_path, layout):
    path = tmp_path / "model.pkl"
    if layout == "current":
        model.save(path)
        state = pickle.loads(path.read_bytes())
        assert state["format_version"] == 1
        assert state["versions"] == {
            name: version(name) for name in ("deep-river", "river", "torch")
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            loaded = type(model).load(path)
    else:
        state = legacy_state(model) if layout == "legacy" else {"estimator": model}
        path.write_bytes(pickle.dumps(state))
        with pytest.warns(UserWarning, match="no version metadata"):
            loaded = type(model).load(path)

    x = {"b": 1.0, "a": 2.0}
    assert loaded.predict_one(x) == model.predict_one(x)
    model.learn_one(x, 4.0)
    loaded.learn_one(x, 4.0)
    _assert_persisted_value(model.module.state_dict(), loaded.module.state_dict())
    _assert_persisted_value(model.optimizer.state_dict(), loaded.optimizer.state_dict())


@pytest.mark.parametrize("package", ["deep-river", "river", "torch"])
def test_checkpoint_warns_on_version_mismatch(model, tmp_path, package):
    path = tmp_path / "model.pkl"
    model.save(path)
    state = pickle.loads(path.read_bytes())
    state["versions"][package] = "0.0.0"
    path.write_bytes(pickle.dumps(state))
    with pytest.warns(UserWarning, match=f"{package} version: '0.0.0'"):
        loaded = type(model).load(path)
    x = {"a": 1.0, "b": 2.0}
    assert loaded.predict_one(x) == model.predict_one(x)


@pytest.mark.parametrize("unsupported", [2, None, True, "1"])
def test_checkpoint_rejects_unsupported_format(model, tmp_path, unsupported):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps({"format_version": unsupported, "estimator": model}))
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        type(model).load(path)


@pytest.mark.parametrize("missing", ["versions", "estimator"])
def test_checkpoint_rejects_incomplete_format(model, tmp_path, missing):
    path = tmp_path / "model.pkl"
    model.save(path)
    state = pickle.loads(path.read_bytes())
    del state[missing]
    path.write_bytes(pickle.dumps(state))
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        type(model).load(path)


def test_legacy_checkpoint_rejects_invalid_optimizer(model, tmp_path):
    path = tmp_path / "model.pkl"
    state = legacy_state(model)
    state["optimizer_state_dict"]["param_groups"] = []
    path.write_bytes(pickle.dumps(state))
    with (
        pytest.warns(UserWarning, match="no version metadata"),
        pytest.raises(ValueError),
    ):
        type(model).load(path)


def test_legacy_checkpoint_rejects_other_type(model, tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(legacy_state(model)))
    with (
        pytest.warns(UserWarning, match="no version metadata"),
        pytest.raises(TypeError),
    ):
        classification.Classifier.load(path)
