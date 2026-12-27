import os
import json
import tempfile

import geojson
import gradio as gr
import plotly.express as px
import polars as pl
import spaces

from huggingface_hub import hf_hub_download, snapshot_download

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.json"), encoding="utf-8") as f:
    GEOPARSE_PROMPT = json.load(f)

print("Downloading model (GGUF)...")
model_path = hf_hub_download(
    repo_id="ianro04/GeoParsePhi",
    filename="Phi-4-mini-instruct.Q6_K.gguf"
)

ref_data = snapshot_download("ianro04/wiki-geoparse-sft", repo_type="dataset", allow_patterns="data/*.parquet")
ref_df = (pl.read_parquet(f"{ref_data}/data/*.parquet").filter(pl.col("task") == "resolve")
    .select(pl.col("mention").str.to_lowercase().alias("key"), "candidates")
    .unique("key", keep="first", maintain_order=True))
rd = lambda x: None if x is None else round(x, 4)
GAZ = {k: [{"name": c["label"], "country": c["country"], "parent": c["parent"], "population": c["population"],
            "lat": rd(c["lat"]), "lon": rd(c["lon"])} for c in cs if c["lat"] is not None] for k, cs in ref_df.iter_rows()}

output_json = {}

@spaces.GPU(duration=45)
def parse_places(input_text):
    if not input_text.strip(): return ""
    from llama_cpp import Llama                  # built per call: ZeroGPU recycles the CUDA context between calls
    llm = Llama(model_path=model_path, n_ctx=2048, n_gpu_layers=-1, verbose=False)
    def ask(user, max_tokens=300):
        out = llm.create_chat_completion(messages=[GEOPARSE_PROMPT, {"role": "user", "content": user}], temperature=0, max_tokens=max_tokens)
        try: return json.loads(out["choices"][0]["message"]["content"])
        except Exception: return None
    ents = ask(f"Task: extract\nText: {input_text}")
    uniq = {}                                    # dedupe case-insensitively, keep the first spelling
    for e in (ents if isinstance(ents, list) else []):
        if isinstance(e, dict) and e.get("entity"): uniq.setdefault(e["entity"].lower(), e)
    ents = list(uniq.values())[:9]
    results = [{"entity": e["entity"], "type": e.get("type"), "lat": None, "lon": None, "matched": None} for e in ents]
    todo = []
    win = lambda m: input_text[max(0, input_text.find(m) - 250): input_text.find(m) + len(m) + 250]   # ~training snippet
    for r in results:                            # 0 candidates: leave null; 1 candidate: copy it; 2+: ask the model
        cs = GAZ.get(r["entity"].lower(), [])
        if len(cs) == 1: r.update(lat=cs[0]["lat"], lon=cs[0]["lon"], matched=cs[0]["name"])
        elif cs: todo.append((r, cs))
    for i in range(0, len(todo), 3):             # up to 3 ambiguous mentions per model call, as in training
        chunk = todo[i:i + 3]
        blocks = "\n".join(f"Mention: {r['entity']}\nCandidates:\n" + "\n".join(json.dumps(c, ensure_ascii=False) for c in cs) for r, cs in chunk)
        pred = ask("Task: resolve\nText: " + "\n\n".join(dict.fromkeys(win(r["entity"]) for r, _ in chunk)) + "\n" + blocks, 400)
        pred = pred if isinstance(pred, list) else []
        for j, (r, cs) in enumerate(chunk):
            p = pred[j] if j < len(pred) and isinstance(pred[j], dict) else {}
            best = next((c for c in cs if (c["lat"], c["lon"]) == (p.get("lat"), p.get("lon"))), cs[0])   # answer must be a real candidate
            r.update(lat=best["lat"], lon=best["lon"], matched=", ".join(dict.fromkeys(x for x in (best["name"], best["parent"], best["country"]) if x)))
    return json.dumps(results, indent=2, ensure_ascii=False)

def get_coord(*places):
    pass

def get_download(export_type, text):
    if export_type != "JSON":
        gr.Info("GeoJSON export is not implemented yet.")   # stub
        return None
    if not text: return None
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        f.write(text)
    return f.name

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
            download_btn = gr.DownloadButton(label="Download File")
    submit_btn.click(fn=parse_places, inputs=[input_text], outputs=[json_output]).then(
        fn=get_download, inputs=[export_dropdown, json_output], outputs=download_btn)
    export_dropdown.change(
        fn=get_download,
        inputs=[export_dropdown, json_output],
        outputs=download_btn
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus())
