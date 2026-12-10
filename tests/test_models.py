import pytest
from PIL import Image
from mathink.models import get_model, OracleModel, FakeModel


def _dummy_image():
    return Image.new("RGB", (64, 64), "white")


def test_oracle():
    model = get_model("oracle")
    assert isinstance(model, OracleModel)
    assert model.predict(_dummy_image(), ref="x^{2}") == "x^{2}"


def test_fake():
    model = get_model("fake")
    assert isinstance(model, FakeModel)
    assert model.predict(_dummy_image(), ref="x^{2}") == "x^{2"


def test_fake_empty_ref():
    model = get_model("fake")
    assert model.predict(_dummy_image(), ref="") == ""
    assert model.predict(_dummy_image(), ref=None) == ""


def test_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("nonexistent")


def test_openai_compat_missing_key():
    with pytest.raises(ValueError, match="Set NONEXISTENT_KEY_12345"):
        get_model("openai-compat", model_id="test", base_url=None, api_key_env="NONEXISTENT_KEY_12345")
