"""Entrypoint for Hugging Face Spaces (runs our FastAPI + Phone Web App on port 7860)."""
import os
import gradio as gr
import uvicorn

try:
    import spaces
except ImportError:
    class _SpacesShim:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _SpacesShim()

from src.app.server import app


@spaces.GPU
def _health_gpu(text: str = "ok") -> str:
    return text


# Mount a tiny Gradio endpoint at /gradio so HF ZeroGPU detects @spaces.GPU,
# while our custom mobile web app stays served directly at "/"!
_demo = gr.Interface(fn=_health_gpu, inputs="text", outputs="text", title="photo2fen")
app = gr.mount_gradio_app(app, _demo, path="/gradio", ssr_mode=False)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
