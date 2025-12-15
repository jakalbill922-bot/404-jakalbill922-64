import hashlib
from typing import List
from PIL import Image
import numpy as np

class SmartSeedSelector:
    """Intelligent seed selection based on image content for better 3D generation consistency."""
    
    def __init__(self, num_candidates: int = 3):
        self.num_candidates = num_candidates
        
    def select_seeds(self, image: Image.Image, base_seed: int = -1) -> List[int]:
        if base_seed >= 0:
            return [base_seed + i * 100 for i in range(self.num_candidates)]
        
        content_hash = self._get_image_hash(image)
        base_seed = int(content_hash[:8], 16) % 10000
        
        seeds = []
        for i in range(self.num_candidates):
            seed = (base_seed + i * 777) % 10000
            seeds.append(seed)
            
        return seeds
    
    def _get_image_hash(self, image: Image.Image) -> str:
        small_image = image.resize((64, 64), Image.LANCZOS)
        if image.mode != 'L':
            small_image = small_image.convert('L')
            
        pixels = np.array(small_image).flatten()
        hash_obj = hashlib.md5(pixels.tobytes())
        return hash_obj.hexdigest()
