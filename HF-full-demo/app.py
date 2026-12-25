import os
import json

import geojson
import gradio as gr
import plotly.express as px
import polars as pl

from huggingface_hub import hf_hub_download

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.json")) as f:
    GEOPARSE_PROMPT = json.load(f).get("content")

print("Downloading model (GGUF)...")
model_path = hf_hub_download(
    repo_id="ianro04/GeoParsePhi",
    filename="Phi-4-mini-instruct.Q6_K.gguf"
)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus())
