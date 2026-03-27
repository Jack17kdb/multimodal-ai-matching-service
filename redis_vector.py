import os
import json
import redis
import numpy as np
from datetime import datetime
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.schema import IndexSchema
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

REDIS_API_KEY = os.getenv("REDIS_API_KEY")

class RedisVectorStore:
	def __init__(self, redis_url: str = f"redis://default:{REDIS_API_KEY}@redis-12544.c15.us-east-1-2.ec2.cloud.redislabs.com:12544"):
		self.redis_client = redis.from_url(redis_url)
		self.index_name = "lostandfound"

		self.schema = IndexSchema.from_dict({
			"index": {
				"name": self.index_name,
				"prefix": "item:",
				"storage_type": "hash"
			},
			"fields": [
				{"name": "item_id", "type": "tag"},
				{"name": "is_lost", "type": "tag"},
				{"name": "description", "type": "text"},
				{"name": "category", "type": "tag"},
				{"name": "color", "type": "tag"},
				{"name": "location", "type": "tag"},
				{"name": "embedding", "type": "vector",
					"attrs": {
						"dims": 512,
						"algorithm": "hnsw",
						"distance_metric": "cosine",
						"datatype": "float32"
					}
				},
				{"name": "created_at", "type": "tag"},
			]
		})

		self.index = SearchIndex(schema=self.schema, redis_client=self.redis_client)

		try:
			self.index.create(overwrite=False)
			print(f"Redis vector index '{self.index_name}' ready")
		except Exception as e:
			if "Index already exists" in str(e):
				print(f"Redis vector index '{self.index_name}' already exists")
			else:
				print(f"Redis index error: {e}")

	def store_item(self, item_id: str, embedding: np.ndarray, metadata: Dict[str, Any]) -> bool:
		try:
			embedding_list = embedding.tolist()

			data = {
				"item_id": item_id,
                "is_lost": str(metadata.get("is_lost", False)).lower(),
                "description": metadata.get("description", ""),
                "category": metadata.get("category", ""),
                "color": metadata.get("color", "") or "",
                "location": metadata.get("location", ""),
                "embedding": embedding_list,
                "created_at": datetime.utcnow().isoformat()
			}

			self.redis_client.hset(f"item:{item_id}", mapping=data)
			return True
		except Exception as e:
			print(f"Error storing item {item_id}: {e}")
            return False

    def search_similar(self, query_embedding: np.ndarray, top_k: int=10, is_lost_query: bool = True) -> List[Dict]:
    	try:
    		vector_query = VectorQuery(
    			vector=query_embedding.tolist(),
    			vector_field_name="embedding",
    			return_fields=["item_id", "description", "category", "color", "is_lost"],
                num_results=top_k,
                return_score=True
    		)

    		results = self.index.query(vector_query)

    		matches = []

    		for result in results:
    			score = float(result.get("vector_score", 0.0))
    			confidence = 1.0 - score

    			result_is_lost = result.get("is_lost", "false").lower() == "true"
    			if result_is_lost == is_lost_query:
    				continue

    			if confidence >= 0.65:
    				matches.append({
    					"item_id": result["item_id"],
    					"confidence": round(confidence * 100, 1),
    					"reasons": self._generate_reasons(result)
    				})

    		matches.sort(key=lambda x: x["confidence"], reverse=True)
    		return matches[:top_k]

    	except Exception as e:
    		print(f"Search error: {e}")
            return []

    def _generate_reasons(self, result: Dict) -> List[str]:
    	reasons = []

    	if result.get("category"):
    		reasons.append(f"Category: {result['category']}")
    	if result.get("color"):
            reasons.append(f"Color: {result['color']}")
        if result.get("description"):
            reasons.append("Similar description")
        return reasons[:3]

    def delete_item(self, item_id: str):
    	self.redis_client.delete(f"item:{item_id}")
