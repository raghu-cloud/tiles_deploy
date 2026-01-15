"""
Simplified FastAPI app exposing only two endpoints:
- POST /upload  -> Upload single image, returns DINOv3 embedding
- POST /find_similar -> Upload an image or embedding JSON to find similar classes

Usage:
    uvicorn fastapi_dinov3_pipeline:app --host 0.0.0.0 --port 8000
"""

import io
import json
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# Import your pipeline class from pipeline.py
from pipeline import DINOv3PatchEmbeddingPipeline


app = FastAPI(title="DINOv3 Embedding API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

PIPELINE = None
PIPELINE_ERROR = None

def get_pipeline():
    global PIPELINE, PIPELINE_ERROR
    if PIPELINE is not None:
        return PIPELINE
    if PIPELINE_ERROR:
        raise RuntimeError(PIPELINE_ERROR)
    if DINOv3PatchEmbeddingPipeline is None:
        PIPELINE_ERROR = "Pipeline class not found. Please add DINOv3PatchEmbeddingPipeline in pipeline.py."
        raise RuntimeError(PIPELINE_ERROR)
    try:
        PIPELINE = DINOv3PatchEmbeddingPipeline()
        return PIPELINE
    except Exception as e:
        PIPELINE_ERROR = str(e)
        raise

pipeline = get_pipeline()
@app.get("/")
async def root():
    """Serve the main frontend page"""
    return FileResponse("static/index.html")

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert('RGB')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")


    try:
        embedding = pipeline.process_single_image(image, image_name=file.filename)
        return JSONResponse({
            "filename": file.filename,
            "embedding_dim": len(embedding),
            "embedding": embedding.tolist()
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")

@app.post("/find_similar")
async def find_similar(file: UploadFile = File(None), embedding_json: str = Form(None), top_k: int = Form(5)):
   

    if file is None and embedding_json is None:
        raise HTTPException(status_code=400, detail="Provide either an image or embedding JSON.")

    if file is not None:
        try:
            image = Image.open(io.BytesIO(await file.read())).convert('RGB')
            query_embedding = pipeline.process_single_image(image, image_name=file.filename)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image upload: {e}")
    else:
        try:
            query_embedding = np.array(json.loads(embedding_json), dtype=float)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid embedding JSON: {e}")

    
    results = pipeline.find_similar_classes(query_embedding, top_k=top_k)
    # Clean up class names and format results
    formatted_results = []
    for class_name, similarity in results:
        clean_name = class_name.replace('_processed', '')
        formatted_results.append({
            "class_name": clean_name,
            "similarity": float(similarity)
        })
    return {"results": formatted_results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_dinov3_pipeline:app", port=8000, reload=True)
