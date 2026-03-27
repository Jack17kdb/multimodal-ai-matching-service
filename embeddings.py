import torch
import open_clip
from PIL import Image
import base64
from io import BytesIO
from typing import List, Tuple, Optional
import numpy as np

class CLIPEmbedder:
	def __init__(self, model_name: str="Vit-B/32", pretrained: str="laion2b_s34b_b79k"):
		print(f"Loading CLIP model: {model_name}...")
		self.model, _, self.preprocess = open_clip.create_model_and_transforms(
			model_name, pretrained=pretrained
		)

		self.tokenizer = open_clip.get_tokenizer(model_name)

		self.device = "cuda" if torch.cuda.is_available() else "cpu"
		self.model = self.model.to(self.device)
		self.model.eval()

		print(f"CLIP model loaded on {self.device}")

	def encode_image(self, image_base64: str) -> np.ndarray:
		image_data = base64.b64decode(image_base64)
		image = Image.open(BytesIO(image_data)).convert("RGB")

		image = self.preprocess(image).unsqueeze(0).to(self.device)

		with torch.no_grad():
			embedding = self.model.encode_image(image)
			embedding = embedding / embedding.norm(dim=-1, keepdim=True)

		return embedding.cpu().numpy().flatten()

	def encode_text(self, text: str) -> np.ndarray:
		with torch.no_grad():
			token = self.tokenizer([text]).to(self.device)
			embedding = self.model.encode_text(token)
			embedding = embedding / embedding.norm(dim=-1, keepdim=True)

		return embedding.cpu().numpy().flatten()

	def encode_item(self, description: str, category: str, location: str, color: Optional[str] = None, images: List[str] = None) -> np.ndarray:
		text_parts = [title, description, category, location]
		if color:
			text_parts.append(f"color: {color}")

		text = " | ".join(text_parts)

		text_emb = self.encode_text(text)

		if images and len(images) > 0:
			image_embs = [self.encode_image(img) for img in images[:5]]
			image_emb = np.mean(image_embs, axis=0)
			image_emb = image_emb / np.linalg.norm(image_emb)

			final_emb = 0.65 * text_emb + 0.35 * image_emb
			final_emb = final_emb / np.linalg.norm(final_emb)
		else:
			final_emb = text_emb

		return final_emb


embedder = CLIPEmbedder()
