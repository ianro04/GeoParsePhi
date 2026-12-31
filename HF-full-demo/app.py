import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
import traceback

ON_ZEROGPU = bool(os.environ.get("SPACES_ZERO_GPU"))
WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/"


def pip_install(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *args])


def install_llama(flavor, force=False):
    extra = ["--force-reinstall", "--no-deps"] if force else []
    pip_install(
        "llama-cpp-python",
        "--only-binary=llama-cpp-python",
        "--extra-index-url",
        WHEEL_INDEX + flavor,
        *extra,
    )


def load_cuda_libs():
    pip_install("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12")
    root = os.path.join(sysconfig.get_paths()["purelib"], "nvidia")
    lib_dirs = [
        os.path.join(root, "cuda_runtime", "lib"),
        os.path.join(root, "cublas", "lib"),
    ]
    os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [os.environ.get("LD_LIBRARY_PATH", "")])
    for name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
        for d in lib_dirs:
            path = os.path.join(d, name)
            if os.path.exists(path):
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def ensure_llama():
    global ON_ZEROGPU
    if ON_ZEROGPU:
        try:
            install_llama("cu124")
            load_cuda_libs()
            import llama_cpp

            return
        except Exception as e:
            # CPU build is the fallback if the CUDA build can't load on ZeroGPU
            print(f"CUDA llama-cpp-python failed to load ({e!r}); using CPU build instead")
            traceback.print_exc()
            ON_ZEROGPU = False
            for name in [m for m in sys.modules if m.startswith("llama_cpp")]:
                del sys.modules[name]
            install_llama("cpu", force=True)
            importlib.invalidate_caches()
            return
    if importlib.util.find_spec("llama_cpp") is None:
        install_llama("cpu")


ensure_llama()

try:
    import spaces

    gpu = spaces.GPU(duration=45)
except ImportError:

    def gpu(fn):
        return fn


import geojson
import gradio as gr
import llama_cpp
import plotly.graph_objects as go
import polars as pl
from huggingface_hub import hf_hub_download, snapshot_download
from llama_cpp import Llama

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.json"), encoding="utf-8") as f:
    GEOPARSE_PROMPT = json.load(f)

print("Downloading model (GGUF)...")
model_path = hf_hub_download(repo_id="ianro04/GeoParsePhi", filename="Phi-4-mini-instruct.Q4_K_M.gguf")

FILESAVER_HEAD = (
    '<meta name="referrer" content="strict-origin-when-cross-origin">'
    '<script src="https://cdn.jsdelivr.net/npm/file-saver@2.0.5/dist/FileSaver.min.js"></script>'
)

EXPORT_JS = """
(text, fmt) => {
  if (!text) return [];
  const isGeo = fmt === "GeoJSON";
  const mime = isGeo ? "application/geo+json;charset=utf-8" : "application/json;charset=utf-8";
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const blob = new Blob([text], { type: mime });
  saveAs(blob, `geoparse_${stamp}.${isGeo ? "geojson" : "json"}`);
  return [];
}
"""

EXPORT_BTN_CSS = """
#output_json .custom-button-label { display: none; }
#output_json .custom-button::before {
  content: "";
  width: 16px;
  height: 16px;
  background-color: currentColor;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2'%3E%3Cpath d='M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4'/%3E%3C/svg%3E") center / contain no-repeat;
}
"""

ref_data = snapshot_download("ianro04/wiki-geoparse-sft", repo_type="dataset", allow_patterns="data/*.parquet")
ref_df = (
    pl.read_parquet(f"{ref_data}/data/*.parquet")
    .filter(pl.col("task") == "resolve")
    .select(pl.col("mention").str.to_lowercase().alias("key"), "candidates")
    .unique("key", keep="first", maintain_order=True)
)


def rd(x):
    return None if x is None else round(x, 4)


GAZ = {
    k: [
        {"name": c["label"], "country": c["country"], "parent": c["parent"], "population": c["population"], "lat": rd(c["lat"]), "lon": rd(c["lon"])}
        for c in cs
        if c["lat"] is not None
    ]
    for k, cs in ref_df.iter_rows()
}

_cpu_llm = None


# Load model with CPU (also the fallback if ZeroGPU is unavailable, out of quota, or fails)
def get_cpu_llm():
    global _cpu_llm
    if _cpu_llm is None:
        print("Loading CPU model into RAM...", flush=True)
        _cpu_llm = Llama(model_path=model_path, n_ctx=2048, n_threads=2, n_threads_batch=2, n_gpu_layers=0, verbose=False)
        print("CPU model ready", flush=True)
    return _cpu_llm


_gpu_llm = None


def get_gpu_llm():
    global _gpu_llm
    if _gpu_llm is None:
        print("GPU worker: loading model", flush=True)
        _gpu_llm = Llama(model_path=model_path, n_ctx=2048, n_gpu_layers=-1, verbose=True)
        print("GPU worker: model loaded, offload supported =", llama_cpp.llama_supports_gpu_offload(), flush=True)
    return _gpu_llm


def run(llm, input_text, progress):
    """Extract -> Gazetteer Lookup -> Resolve (up to 3 ambiguous mentions per call); returns the result as JSON list."""

    def ask(user, max_tokens=300):
        out = llm.create_chat_completion(messages=[GEOPARSE_PROMPT, {"role": "user", "content": user}], temperature=0, max_tokens=max_tokens)
        try:
            return json.loads(out["choices"][0]["message"]["content"])
        except Exception:
            return None

    progress(0.25, desc="Extracting place names...")
    ents = ask(f"Task: extract\nText: {input_text}")
    uniq = {}  # dedupe case-insensitively, keep the first spelling
    for e in ents if isinstance(ents, list) else []:
        if isinstance(e, dict) and e.get("entity"):
            uniq.setdefault(e["entity"].lower(), e)
    ents = list(uniq.values())[:9]
    results = [{"entity": e["entity"], "type": e.get("type"), "lat": None, "lon": None, "matched": None} for e in ents]
    progress(0.55, desc="Looking up places in the gazetteer...")
    todo = []

    def win(m):
        return input_text[max(0, input_text.find(m) - 250) : input_text.find(m) + len(m) + 250]  # ~training snippet

    for r in results:  # 0 candidates: leave null; 1 candidate: copy it; 2+: ask the model
        cs = GAZ.get(r["entity"].lower(), [])
        if len(cs) == 1:
            r.update(lat=cs[0]["lat"], lon=cs[0]["lon"], matched=cs[0]["name"])
        elif cs:
            todo.append((r, cs))
    for i in range(0, len(todo), 3):
        chunk = todo[i : i + 3]
        progress(0.6 + 0.35 * i / len(todo), desc=f"Resolving ambiguous places ({i // 3 + 1}/{(len(todo) + 2) // 3})...")
        blocks = "\n".join(f"Mention: {r['entity']}\nCandidates:\n" + "\n".join(json.dumps(c, ensure_ascii=False) for c in cs) for r, cs in chunk)
        pred = ask("Task: resolve\nText: " + "\n\n".join(dict.fromkeys(win(r["entity"]) for r, _ in chunk)) + "\n" + blocks, 400)
        pred = pred if isinstance(pred, list) else []
        for j, (r, cs) in enumerate(chunk):
            p = pred[j] if j < len(pred) and isinstance(pred[j], dict) else {}
            best = next((c for c in cs if (c["lat"], c["lon"]) == (p.get("lat"), p.get("lon"))), cs[0])  # answer must be a real candidate
            r.update(
                lat=best["lat"], lon=best["lon"], matched=", ".join(dict.fromkeys(x for x in (best["name"], best["parent"], best["country"]) if x))
            )
    return results


@gpu
def parse_gpu(input_text, progress=gr.Progress()):
    global _gpu_llm
    print("GPU worker: task started", flush=True)
    try:
        progress(0.05, desc="Loading model on GPU..." if _gpu_llm is None else "GPU model ready")
        return run(get_gpu_llm(), input_text, progress)
    except Exception:
        _gpu_llm = None  # Rebuild next time in case the CUDA context went stale
        traceback.print_exc()
        sys.stderr.flush()
        raise


def parse_places(input_text, progress):
    if not input_text.strip():
        return []
    if ON_ZEROGPU:
        progress(0, desc="Waiting for a ZeroGPU worker...")
        try:
            return parse_gpu(input_text, progress=progress)
        except Exception as e:
            print(f"ZeroGPU failed ({e!r}); falling back to CPU")
            traceback.print_exc()
    progress(0.05, desc="Loading model on CPU (can take a while)..." if _cpu_llm is None else "CPU model ready")
    return run(get_cpu_llm(), input_text, progress)


def render_json(results, fmt):
    if not results:
        return ""
    if isinstance(results, str):
        results = json.loads(results)
    if fmt == "GeoJSON":
        data = geojson.FeatureCollection(
            [
                geojson.Feature(
                    geometry=geojson.Point((r["lon"], r["lat"])) if r["lat"] is not None else None,  # GeoJSON is (lon, lat)
                    properties={k: r[k] for k in ("entity", "type", "matched")},
                )
                for r in results
            ]
        )
    else:
        data = results
    return json.dumps(data, indent=2, ensure_ascii=False)


def render_map(results):
    pts = [r for r in results or [] if r["lat"] is not None]
    lats = [r["lat"] for r in pts]
    lons = [r["lon"] for r in pts]
    fig = go.Figure(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="markers",
            marker={"size": 12},
            text=[f"{r['entity']}<br>{r['matched']}" for r in pts],
            hoverinfo="text",
        )
    )
    center = {"lat": sum(lats) / len(lats), "lon": sum(lons) / len(lons)} if pts else {"lat": 20, "lon": 0}
    fig.update_layout(
        map={"style": "open-street-map", "center": center, "zoom": 3 if pts else 0},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
    )
    return fig


def parse_ui(input_text, fmt, progress=gr.Progress()):
    results = parse_places(input_text, progress)
    progress(0.97, desc="Formatting output...")
    return results, render_json(results, fmt)


with gr.Blocks() as demo:
    gr.Markdown("# GeoParsePhi: Basic Geoparser")
    gr.Markdown("### By Ian Rodriguez")
    gr.Markdown("Enter natural language with geographic locations for those locations to be parsed into coordinates in JSON format.")
    gr.Markdown(
        "This space utilizes a fine-tuned Phi-4-mini-instruct, [linked here](https://huggingface.co/ianro04/GeoParsePhi). You can copy/export the resulting coordinates as is or convert to proper GeoJSON.<br>Note: Uses ZeroGPU when available and basic CPU as a fallback, which can be <u>very</u> slow.<br><br>"
    )

    results_state = gr.State([])
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                lines=5,
                placeholder="Enter text...",
                label="Input Text",
                elem_id="input_text",
                html_attributes=gr.InputHTMLAttributes(spellcheck=True),
            )
            submit_btn = gr.Button("Parse")
        with gr.Column():
            with gr.Tabs(selected="json_div"):
                with gr.Tab("JSON Output", id="json_div"):
                    export_btn = gr.Button(value="Download", size="sm", scale=0)
                    json_output = gr.Code(
                        buttons=["copy", export_btn],
                        lines=8,
                        max_lines=20,
                        label="Output JSON",
                        language="json",
                        elem_id="output_json",
                        interactive=False,
                    )
                with gr.Tab("Map Output", id="map_div") as map_tab:
                    map_plot = gr.Plot(show_label=False, buttons="export")
            export_dropdown = gr.Dropdown(choices=["JSON", "GeoJSON"], value="JSON", label="Select Export Format")
    submit_btn.click(fn=parse_ui, inputs=[input_text, export_dropdown], outputs=[results_state, json_output]).then(
        fn=render_map, inputs=results_state, outputs=map_plot
    )
    map_tab.select(fn=render_map, inputs=results_state, outputs=map_plot)
    export_dropdown.change(fn=render_json, inputs=[results_state, export_dropdown], outputs=json_output)
    export_btn.click(fn=None, inputs=[json_output, export_dropdown], outputs=[], js=EXPORT_JS)

t_citrus = gr.themes.Citrus().set(
    block_padding="3px 6px",
    layout_gap="12px",
    button_small_padding="8px",
)

if __name__ == "__main__":
    demo.launch(head=FILESAVER_HEAD, css=EXPORT_BTN_CSS, server_name="0.0.0.0", server_port=7860, ssr_mode=False, theme=t_citrus)
