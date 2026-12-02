from pathlib import Path

import joblib
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from readmission import config, demo_examples  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app(real_like_artifact, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    joblib.dump(real_like_artifact, path)
    monkeypatch.setattr(config, "MODEL_PATH", path)
    return AppTest.from_file(APP, default_timeout=60).run()


def test_examples_share_the_same_keys():
    keys = set(demo_examples.START)
    for _, values in demo_examples.EXAMPLES:
        assert set(values) == keys


def test_example_button_fills_the_form(real_like_artifact, tmp_path, monkeypatch):
    app = _app(real_like_artifact, tmp_path, monkeypatch)
    app.button(key="example_lower").click().run()
    assert not app.exception
    assert app.number_input(key="age").value == 45
    assert app.number_input(key="inpatient").value == 0
    assert app.text_input(key="diag_1").value == "250"
    assert app.selectbox(key="gender_en").value == "Male"
    assert app.selectbox(key="a1c_en").value == "Norm"


def test_example_survives_a_language_switch_and_can_be_undone(
    real_like_artifact, tmp_path, monkeypatch
):
    app = _app(real_like_artifact, tmp_path, monkeypatch)
    app.button(key="example_higher").click().run()
    app.radio(key="lang").set_value("es").run()
    assert not app.exception
    assert app.number_input(key="inpatient").value == 4
    assert app.selectbox(key="insulin_es").value == "Up"
    app.button(key="example_start").click().run()
    assert app.number_input(key="inpatient").value == 2
    assert app.selectbox(key="insulin_es").value == "Steady"


def test_example_sets_every_dropdown_of_the_language_in_use(
    real_like_artifact, tmp_path, monkeypatch
):
    app = _app(real_like_artifact, tmp_path, monkeypatch)
    app.button(key="example_lower").click().run()
    for key in ("gender", "admission_type", "admission_source", "a1c", "insulin", "payer"):
        assert app.selectbox(key=f"{key}_en").value == demo_examples.LOWER[key]
