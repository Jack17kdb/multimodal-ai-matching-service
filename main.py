from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from datetime import datetime

from models import MatchRequest, MatchingResponse, MatchResult
from embeddings import embedder
from redis_vector import RedisVectorStore

app = FastAPI(title="Lost & Found Multimodal Matcher")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://kinap.onrender.com/", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_store = RedisVectorStore()

@app.post("/match", response_model=MatchingResponse)
async def match_item(request: MatchRequest):
    try:
        embedding = embedder.encode_item(
            description=request.item.description,
            category=request.item.category,
            location=request.item.location,
            images=[img.image_base64 for img in request.images]
        )
        
        vector_store.store_item(
            item_id=request.item.item_id,
            embedding=embedding,
            metadata={
                "description": request.item.description,
                "category": request.item.category,
                "color": request.item.color,
                "location": request.item.location,
                "is_lost": request.item.is_lost
            }
        )
        
        matches = vector_store.search_similar(
            query_embedding=embedding,
            top_k=8,
            is_lost_query=request.item.is_lost
        )
        
        match_results = [
            MatchResult(
                item_id=m["item_id"],
                confidence=m["confidence"],
                reasons=m["reasons"]
            ) for m in matches
        ]
        
        return MatchingResponse(
            item_id=request.item.item_id,
            matches=match_results,
            processed_at=datetime.utcnow().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "CLIP ViT-B/32", "vector_store": "Redis"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)

