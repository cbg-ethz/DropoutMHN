from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mhn.dmhn import ConstantColumnError, dMHN, dMHNOptimizer
from mhn.dmhn._engine import target_grad
from mhn.dmhn.likelihood import Cohort


@pytest.fixture
def data():
    x = np.tile(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=int), (12, 1))
    return pd.DataFrame(x, columns=["A", "B"])


@pytest.mark.parametrize("bad", [[[0.3, 1], [1, 0]], [[np.nan, 0], [1, 1]], [["0", "1"], ["1", "0"]]])
def test_binary_validation(bad):
    with pytest.raises(ValueError):
        dMHNOptimizer().load_data_matrix(bad, 2)


@pytest.mark.parametrize("count", [-1, 0, 1.5, True, "5"])
def test_exact_positive_count(data, count):
    with pytest.raises(ValueError):
        dMHNOptimizer().load_data_from_dataframe(data, count)


@pytest.mark.parametrize("value", [0, 1])
def test_constant_full_data(value):
    x = np.array([[value, 0], [value, 1], [value, 0]])
    with pytest.raises(ConstantColumnError):
        dMHNOptimizer().load_data_matrix(x, 4).train(lam=0.02)


def test_constant_cv_error_is_before_any_fit(monkeypatch):
    x = np.zeros((30, 2), dtype=int)
    x[0, 0] = 1
    x[::2, 1] = 1
    opt = dMHNOptimizer().load_data_from_dataframe(pd.DataFrame(x, columns=["Rare", "Common"]), 10)
    calls = []
    monkeypatch.setattr(opt, "_fit", lambda *a, **kw: calls.append(1))
    with pytest.raises(ConstantColumnError) as exc:
        opt.cross_validate([0.01, 0.1], nfolds=5, seed=0)
    assert exc.value.columns == ("Rare",)
    assert exc.value.fold is not None
    assert calls == []
    np.testing.assert_array_equal(opt.data, x)


def test_cv_counts_and_scoring(data, monkeypatch):
    opt = dMHNOptimizer().load_data_from_dataframe(data, 17)
    seen = []

    def fake_fit(x, d, lam, **kwargs):
        seen.append((x.copy(), d, lam))
        c = Cohort.from_data(x, d)
        return SimpleNamespace(x=opt._initial(x, d)), c

    monkeypatch.setattr(opt, "_fit", fake_fit)
    cv = opt.cross_validate([0.01, 0.02], nfolds=5, seed=19)
    assert sum(f["validation_dropouts"] for f in cv.folds) == 17
    assert sorted(np.concatenate([f["validation"] for f in cv.folds])) == list(range(len(data)))
    assert len(seen) == 10
    for k, f in enumerate(cv.folds):
        assert f["train_dropouts"] + f["validation_dropouts"] == 17
        assert set(f["train"]).isdisjoint(f["validation"])
        beta = opt._initial(opt.data[f["train"]], f["train_dropouts"])
        expected = Cohort.from_data(opt.data[f["validation"]], f["validation_dropouts"]).score_and_gradient(
            beta, mean=True
        )[0]
        assert cv.table.iloc[0, k] == pytest.approx(expected)
    assert cv.selected_lambda == 0.02  # identical scores => choose strongest eligible


def test_cv_dropout_boundary(data):
    opt = dMHNOptimizer().load_data_from_dataframe(data, 1)
    with pytest.raises(ValueError, match="no dropout outcomes"):
        opt.cross_validate([0.01], nfolds=5, seed=5)


def test_fit_target_and_uq_scaling(data):
    opt = dMHNOptimizer().load_data_from_dataframe(data, 19)
    fit = opt.train(lam=0.03)
    c = Cohort.from_data(data, 19)
    value, grad = target_grad(fit.parameters, c.n, c.counts, c.dropouts, c.size * 0.03, opt.eps, 0)
    assert fit.meta["objective"] == pytest.approx(-value / c.size)
    assert fit.meta["alpha"] == pytest.approx(c.size * 0.03)
    assert np.max(np.abs(grad / c.size)) < 2e-5
    assert fit.meta["log_base_prior"] == "flat"
    assert fit.log_theta.shape == (3, 2)


def test_fit_cv_roundtrip_and_reproducibility(data):
    opt = dMHNOptimizer().load_data_from_dataframe(data, 20)
    cv = opt.cross_validate([0.01, 0.03], nfolds=3, seed=17)
    result = opt.train()
    assert result.meta["lambda"] == cv.selected_lambda
    second = dMHNOptimizer().load_data_from_dataframe(data, 20)
    cv2 = second.cross_validate([0.01, 0.03], nfolds=3, seed=17)
    np.testing.assert_allclose(cv.table.iloc[:, :3], cv2.table.iloc[:, :3])


def test_csv_input_no_patient_identifier_coercion(tmp_path, data):
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    opt = dMHNOptimizer().load_data_from_csv(path, 20)
    assert opt.events == ["A", "B"]
    path.write_text("A,A\n0,1\n1,0\n")
    with pytest.raises(ValueError, match="Duplicate"):
        opt.load_data_from_csv(path, 20)


def test_model_io(tmp_path):
    m = dMHN(np.random.default_rng(3).normal(size=(4, 3)), -0.76431, ["A", "B", "C"], {"custom": 17})
    for suffix in ["json", "csv"]:
        path = tmp_path / f"model.{suffix}"
        m.save(path)
        restored = dMHN.load(path)
        np.testing.assert_array_equal(m.log_theta, restored.log_theta)
        assert restored.log_delta0 == m.log_delta0
        assert restored.events == m.events
        assert restored.meta == m.meta
    (tmp_path / "model.meta.json").unlink()
    with pytest.raises(ValueError, match="base rate"):
        dMHN.load(tmp_path / "model.csv")


def test_csv_integrity(tmp_path):
    m = dMHN(np.zeros((3, 2)), 0)
    path = tmp_path / "model.csv"
    m.save(path)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="do not match"):
        dMHN.load(path)


def test_data_not_modified(data):
    before = data.copy(deep=True)
    opt = dMHNOptimizer().load_data_from_dataframe(data, 10)
    opt.data[0, 0] = 1 - opt.data[0, 0]
    pd.testing.assert_frame_equal(data, before)


def test_loading_new_cohort_does_not_reuse_old_dropout_count():
    opt = dMHNOptimizer().load_data_matrix(np.tile([[0], [1]], (3, 1)), 3)
    opt.load_data_matrix(np.tile([[0], [1]], (4, 1)))
    assert opt.dropout_count is None
    with pytest.raises(ValueError, match="exact empirical dropout_count"):
        opt.train(lam=0.01)


def test_dataframe_event_order_is_checked():
    x = pd.DataFrame(np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (5, 1)), columns=["A", "B"])
    opt = dMHNOptimizer().load_data_matrix(x, 8)
    fit = opt.train(lam=0.02)
    with pytest.raises(ValueError, match="names/order"):
        fit.log_likelihood(x[["B", "A"]], 8)
    with pytest.raises(ValueError, match="names/order"):
        fit.most_likely_sequences(x[["B", "A"]])
    with pytest.raises(ValueError, match="names/order"):
        opt.result._check_columns(x[["B", "A"]])
