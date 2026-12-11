from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(
    title="SiteGuard — Construction PPE API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/model/status")
def model_status() -> JSONResponse:
    # Vercel Serverless runs lightweight metadata; real YOLOv8n ONNX inference
    # executes directly in the user's browser via WebAssembly (/best.onnx)
    # to avoid AWS Lambda C++ binary / bundle size crashes.
    return JSONResponse(
        {
            "status": "client-onnx",
            "modelName": "YOLOv8n",
            "experiment": "Experiment 2 · 15 Epochs",
            "modelUrl": "/best.onnx",
            "runtime": "onnxruntime-web",
            "persistence": "stateless",
            "numClasses": 12,
        }
    )


@app.get("/api/analyses")
def list_analyses() -> JSONResponse:
    return JSONResponse({"analyses": [], "persistence": "stateless"})
