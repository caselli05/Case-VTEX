"""Entry point of the Hugging Face Space (Gradio SDK, free CPU tier).

A Gradio Space just runs this file and expects a web server on port 7860, so it
starts the project's FastAPI demo (app/server.py) instead of building a Gradio UI.
"""
import os

import uvicorn

from app.server import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
