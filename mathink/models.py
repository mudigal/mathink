"""Model adapters: each one turns an image into a LaTeX string."""

import base64                  # turns image bytes into text, so they can be sent in a request
import io                      # an in-memory file, so the image never touches the disk
import os                      # read environment variables such as API keys
from PIL import Image

PROMPT = ("Transcribe the handwritten mathematical expression in this image "
          "into LaTeX. Output only the LaTeX, without $ signs or explanation.")


class Model:
    """The shape every adapter follows."""
    name = "base"

    def predict(self, image: Image.Image, ref: str | None = None) -> str:
        raise NotImplementedError      # each adapter must write its own version

    def predict_with_meta(self, image, ref=None):
        """Return (text, finish_reason). Test models have no finish reason."""
        return self.predict(image, ref), None


class OracleModel(Model):
    """Test only: returns the correct answer. Shows the best achievable scores."""
    name = "oracle"

    def predict(self, image, ref=None):
        return ref


class FakeModel(Model):
    """Test only: returns the correct answer minus its last character."""
    name = "fake"

    def predict(self, image, ref=None):
        return (ref or "")[:-1]


class OpenAICompatModel(Model):
    """Any server that speaks the OpenAI chat API: vLLM, OpenAI and others."""

    def __init__(self, model_id, base_url=None, api_key_env="OPENAI_API_KEY", temperature=0.0, max_tokens=1024):
        from openai import OpenAI
        self.name = model_id
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        api_key = os.environ.get(api_key_env, "")
        # local servers (vLLM) don't need a real key; remote APIs do
        if not api_key and base_url is None:
            raise ValueError(f"Set {api_key_env} or pass --base-url for a local server")
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")

    def predict_with_meta(self, image, ref=None):      # ref is ignored: a real model never sees the answer
        buf = io.BytesIO()
        image.save(buf, format="PNG")        # write the image into memory as a PNG
        b64 = base64.b64encode(buf.getvalue()).decode()
        response = self.client.chat.completions.create(
            model=self.model_id,
            temperature=self.temperature,    # 0 = always give the most likely answer
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": PROMPT},
            ]}],
        )

        choice = response.choices[0]
        return choice.message.content or "", choice.finish_reason

    def predict(self, image, ref=None):
        return self.predict_with_meta(image, ref)[0]


def get_model(kind, **kwargs):
    """Create an adapter by name, e.g. get_model("fake")."""
    if kind == "oracle":
        return OracleModel()
    if kind == "fake":
        return FakeModel()
    if kind == "openai-compat":
        return OpenAICompatModel(**kwargs)
    raise ValueError(f"Unknown model type: {kind}")