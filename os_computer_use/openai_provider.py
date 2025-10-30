import io
import json
from base64 import b64encode
from PIL import Image
from openai import OpenAI


class OpenAIGroundingProvider:
    def __init__(self, api_key=None, model="gpt-4o"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def _encode_image_to_base64(self, image_data):
        # image_data may be a file path or raw bytes
        if isinstance(image_data, str):
            with open(image_data, "rb") as f:
                raw = f.read()
            img = Image.open(io.BytesIO(raw))
        else:
            img = Image.open(io.BytesIO(image_data))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = b64encode(buf.getvalue()).decode("utf-8")
        return "data:image/png;base64," + b64, img.size  # return (data_url, (w, h))

    def call(self, prompt, image_data):
        data_url, (width, height) = self._encode_image_to_base64(image_data)

        system_msg = (
            "You are a UI grounding model. "
            "Given a screenshot of a desktop and an instruction, "
            "you identify the SINGLE BEST on-screen target. "
            "Respond ONLY with valid JSON of the form "
            "{\"x\": <int>, \"y\": <int>} "
            "where x,y are pixel coordinates of the center of that target. "
            "The top-left corner of the screenshot is (0,0). "
            "Do not include any explanation or extra keys."
        )

        user_text = (
            f"Instruction: {prompt}\n"
            f"Screenshot resolution: {width}x{height} px\n"
            "Return ONLY JSON."
        )

        # Here: use chat.completions instead of responses
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_msg,
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": user_text,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url
                            },
                        },
                    ],
                },
            ],
            # important: we are NOT asking for tool calling here,
            # we are asking for plain JSON text.
            temperature=0,
        )

        raw_output = resp.choices[0].message.content.strip()

        # we expect the model to return something like:
        # {"x": 123, "y": 45}
        coords = json.loads(raw_output)
        x = coords["x"]
        y = coords["y"]

        return (x, y)
