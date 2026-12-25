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

output_json = ""

def parse_places(input_text):
    pass

def get_coord(*places):
    pass

def get_download(export_type):
    pass

with gr.Blocks() as demo:
    gr.Markdown("# GeoParsePhi: Basic Geoparser")
    gr.Markdown("### By Ian Rodriguez")
    gr.Markdown("Enter natural language with geographic locations for those locations to be parsed into coordinates in JSON format.")
    gr.Markdown("This space utilizes a fine-tuned Phi-4-mini-instruct, [linked here](https://huggingface.co/ianro04/GeoParsePhi). You can copy/export the resulting coordinates as is or convert to proper GeoJSON.")

    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(lines=5, placeholder="Enter text...", label="Input Text", elem_id="input_text")
            submit_btn = gr.Button("Parse")
        with gr.Column():
            with gr.Tab("JSON Output"):
                json_output = gr.Textbox(lines=8, placeholder="Coordinates will output here in JSON format.", label="Output JSON", elem_id="output_json", interactive=False)
            with gr.Tab("Map Output"):
                pass
            export_dropdown = gr.Dropdown(
                choices=["JSON", "GeoJSON"],
                value="JSON",
                label="Select Export Format"
            )
            download_btn = gr.DownloadButton(
                label="Download File",
                value=get_download("JSON") # Pre-load default format on startup
            )
    submit_btn.click(fn=parse_places, inputs=[input_text], outputs=[json_output])
    format_dropdown.change(
        fn=get_download,
        inputs=format_dropdown,
        outputs=download_btn
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus())
