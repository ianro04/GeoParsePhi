import os
import json

from huggingface_hub import hf_hub_download

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.json")) as f:
    GEOPARSE_PROMPT = "".join(json.load(f))
