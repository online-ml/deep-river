import pickle

import pytest
import torch
from river import ensemble, preprocessing

from deep_river import classification, regression
from deep_river.utils.estimator_checks import _assert_persisted_estimator, _prediction


@pytest.mark.parametrize("method", ["pickle", "clone"])
@pytest.mark.parametrize("classifier", [False, True])
def test_pipeline_continues_training(classifier, method):
    module = torch.nn.Sequential(torch.nn.Linear(2, 1))
    if classifier:
        estimator = classification.Classifier(
            module=module,
            loss_fn="cross_entropy",
            optimizer_fn="adam",
            is_class_incremental=True,
            is_feature_incremental=True,
        )
    else:
        estimator = regression.Regressor(
            module=module,
            loss_fn="mse",
            optimizer_fn="adam",
            is_feature_incremental=True,
        )
    pipeline = preprocessing.StandardScaler() | estimator
    pipeline.learn_one({"a": 1.0, "b": 2.0}, 0)
    pipeline.learn_one({"a": 3.0, "b": 1.0, "c": 4.0}, 1)
    if method == "pickle":
        restored = pickle.loads(pickle.dumps(pipeline))
    else:
        restored = pipeline.clone(include_attributes=True)

    x = {"c": 2.0, "b": 3.0, "a": 4.0}
    for model in (pipeline, restored):
        assert model[0].counts == {"a": 2, "b": 2, "c": 1}
    assert _prediction(pipeline, x) == _prediction(restored, x)
    _assert_persisted_estimator(pipeline[-1], restored[-1])

    pipeline.learn_one(x, 0)
    restored.learn_one(x, 0)
    assert pipeline[0].means == restored[0].means
    assert pipeline[0].vars == restored[0].vars
    _assert_persisted_estimator(pipeline[-1], restored[-1])
    assert _prediction(pipeline, x) == _prediction(restored, x)


def test_stateful_clone_overrides_lr_after_target_expansion():
    model = regression.MultiTargetRegressor(
        module=torch.nn.Sequential(torch.nn.Linear(2, 1)),
        optimizer_fn="adam",
        is_target_incremental=True,
    )
    x = {"a": 1.0, "b": 2.0}
    model.learn_one(x, {"first": 2.0, "second": 1.0})
    params = {"lr": 0.02, "copy_weights": True}
    clone = model.clone(params, include_attributes=True)
    assert params == {"lr": 0.02, "copy_weights": True}
    assert clone.lr == clone.optimizer.param_groups[0]["lr"] == 0.02
    assert model.lr == model.optimizer.param_groups[0]["lr"] == 0.001
    prediction = model.predict_one(x)
    assert clone.predict_one(x) == prediction
    clone.learn_one(x, {"first": 4.0, "second": 3.0})
    assert model.predict_one(x) == prediction
    assert clone.predict_one(x) != prediction


def test_stateful_clone_has_independent_window():
    model = regression.RollingRegressor(
        **next(regression.RollingRegressor._unit_test_params())
    )
    model.learn_one({"a": 1.0}, 2.0)
    clone = model.clone(include_attributes=True)
    _assert_persisted_estimator(model, clone)
    clone.learn_one({"a": 2.0}, 3.0)
    assert len(model._x_window) == 1
    assert len(clone._x_window) == 2


def test_weights_only_clone_starts_with_fresh_optimizer():
    model = regression.Regressor(
        module=torch.nn.Sequential(torch.nn.Linear(2, 1)),
        loss_fn="mse",
        optimizer_fn="adam",
    )
    model.learn_one({"a": 1.0, "b": 2.0}, 3.0)
    clone = model.clone({"lr": 0.02}, copy_weights=True)
    assert clone.lr == clone.optimizer.param_groups[0]["lr"] == 0.02
    assert not clone.observed_features
    assert not clone.optimizer.state
    assert clone.module[0].weight is not model.module[0].weight
    torch.testing.assert_close(clone.module.state_dict(), model.module.state_dict())
    with pytest.raises(ValueError, match="optimizer_fn"):
        model.clone({"optimizer_fn": "sgd"}, include_attributes=True)


def test_bagging_starts_with_independent_fresh_estimators():
    model = regression.Regressor(
        module=torch.nn.Sequential(torch.nn.Linear(2, 1)),
        loss_fn="mse",
        optimizer_fn="adam",
        gradient_clip_value=0.5,
    )
    x = {"a": 1.0, "b": 2.0}
    model.learn_one(x, 3.0)
    bag = ensemble.BaggingRegressor(model=model, n_models=2, seed=42)
    for member in bag:
        assert not member.observed_features
        assert not member.optimizer.state
        assert member.gradient_clip_value == model.gradient_clip_value
    assert bag[0].module[0].weight is not bag[1].module[0].weight
    bag.learn_one(x, 2.0)
    assert bag.predict_one(x) == pytest.approx(sum(m.predict_one(x) for m in bag) / 2)
