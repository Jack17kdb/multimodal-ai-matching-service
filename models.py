from pydantic import BaseModel, Field
from PIL import Image
from typing import List, Optional
import base64
from io import BytesIO

class ItemData(BaseModel):
	item_id: str
	description: str = Field(..., min_length=5, max_length=1000)
	category: str = Field(..., min_length=2, max_length=100)
	location: str = Field(..., min_length=2, max_length=100)
	color: Optional[str] = None
	is_lost: bool

class ImageData(BaseModel):
	image_base64: str
	filename: Optional[str] = None

class MatchRequest(BaseModel):
	item: ItemData
	images: List[ImageData] = Field(default_factory=list)

class MatchResults(BaseModel):
	item_id: str
	confidence: float
	reasons: List[str]

class MatchingResponse(BaseModel):
	item_id: str
	matches: List[MatchResults]
	processed_at: str

