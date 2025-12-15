
from __future__ import annotations

import base64
import io
import time
from datetime import datetime
from typing import Optional

from PIL import Image
import pyspz
import torch
import gc

from config import Settings, settings
from logger_config import logger
from schemas import GenerateRequest, GenerateResponse, TrellisParams, TrellisRequest, TrellisResult
from modules.image_edit.qwen_edit_module import QwenEditModule
from modules.background_removal.rmbg_manager import BackgroundRemovalService    
from modules.gs_generator.trellis_manager import TrellisService
from modules.smart_seed_selector import SmartSeedSelector
from modules.utils import secure_randint, set_random_seed, decode_image, to_png_base64, save_files
from modules.image_enhancer import apply_subtle_3d_enhancement

class GenerationPipeline:
    def __init__(self, settings: Settings = settings):
        self.settings = settings

        # Initialize modules
        self.qwen_edit = QwenEditModule(settings)
        self.rmbg = BackgroundRemovalService(settings)
        self.trellis = TrellisService(settings)
        self.seed_selector = SmartSeedSelector(num_candidates=3)

    async def startup(self) -> None:
        """Initialize all pipeline components."""
        logger.info("Starting pipeline")
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)

        await self.qwen_edit.startup()
        await self.rmbg.startup()
        await self.trellis.startup()

        logger.info("Warming up generator...")
        await self.warmup_generator()
        self._clean_gpu_memory()

        logger.success("Warmup is complete. Pipeline ready to work.")

    async def shutdown(self) -> None:
        """Shutdown all pipeline components."""
        logger.info("Closing pipeline")

        # Shutdown all modules
        await self.qwen_edit.shutdown()
        await self.rmbg.shutdown()
        await self.trellis.shutdown()

        logger.info("Pipeline closed.")

    def _clean_gpu_memory(self) -> None:
        """
        Clean the GPU memory.
        """
        gc.collect()
        torch.cuda.empty_cache()

    async def warmup_generator(self) -> None:
        """Function for warming up the generator"""

        temp_image = Image.new("RGB",(64,64),color=(128,128,128))
        buffer = io.BytesIO()
        temp_image.save(buffer, format="PNG")
        temp_imge_bytes = buffer.getvalue()
        await self.generate_from_upload(temp_imge_bytes,seed=42)

    async def generate_from_upload(self, image_bytes: bytes, seed: int) -> bytes:
        """
        Generate 3D model from uploaded image file and return PLY as bytes.     

        Args:
            image_bytes: Raw image bytes from uploaded file

        Returns:
            PLY file as bytes
        """
        # Encode to base64
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        # Create request
        request = GenerateRequest(
            prompt_image=image_base64,
            prompt_type="image",
            seed=seed
        )

        # Generate
        response = await self.generate_gs(request)

        # Return binary PLY
        if not response.ply_file_base64:
            raise ValueError("PLY generation failed")

        return response.ply_file_base64

    async def generate_gs(self, request: GenerateRequest) -> GenerateResponse:  
        """
        Execute full generation pipeline with retry logic.

        Args:
            request: Generation request with prompt and settings

        Returns:
            GenerateResponse with generated assets
        """
        t1 = time.time()
        logger.info(f"New generation request")

        # Decode input image
        image = decode_image(request.prompt_image)
        
        # Get candidate seeds
        candidate_seeds = self.seed_selector.select_seeds(image, request.seed)
        logger.info(f"Trying seeds: {candidate_seeds}")
        
        best_result = None
        best_seed = candidate_seeds[0]
        
        # Try each seed until we get a successful generation
        for attempt_seed in candidate_seeds:
            try:
                logger.info(f"Attempting generation with seed {attempt_seed}")
                
                # Set seed
                set_random_seed(attempt_seed)

                # 1. Edit the image using Qwen Edit
                image_edited = self.qwen_edit.edit_image(prompt_image=image, seed=attempt_seed)

                image_without_background = self.rmbg.remove_background(image_edited)    
                # 2.5. Apply subtle 3D enhancement (saturation +12%, contrast -3%)
                image_enhanced = apply_subtle_3d_enhancement(image_without_background)

                trellis_result: Optional[TrellisResult] = None

                # Resolve Trellis parameters from request
                trellis_params: TrellisParams = request.trellis_params

                # 3. Generate the 3D model
                trellis_result = self.trellis.generate(
                    TrellisRequest(
                        image=image_enhanced,
                        seed=attempt_seed,
                        params=trellis_params
                    )
                )
                
                if trellis_result and trellis_result.ply_file:
                    # Success! Use this result
                    best_result = trellis_result
                    best_seed = attempt_seed
                    logger.info(f"Successfully generated with seed {attempt_seed}")
                    break
                else:
                    logger.warning(f"Generation failed with seed {attempt_seed}, trying next seed")
                    
            except Exception as e:
                logger.warning(f"Error with seed {attempt_seed}: {e}, trying next seed")
                continue
        
        # If no successful generation, use the last attempt
        if not best_result:
            logger.error("All seed attempts failed, using fallback")
            # Fallback: try one more time with original logic
            set_random_seed(request.seed if request.seed >= 0 else 42)
            image_edited = self.qwen_edit.edit_image(prompt_image=image, seed=request.seed)
            image_without_background = self.rmbg.remove_background(image_edited)
            # 2.5. Apply subtle 3D enhancement (saturation +12%, contrast -3%)
            image_enhanced = apply_subtle_3d_enhancement(image_without_background)
            best_result = self.trellis.generate(
                TrellisRequest(
                    image=image_enhanced,
                    seed=request.seed,
                    params=request.trellis_params
                )
            )

        # Save generated files
        if self.settings.save_generated_files:
            save_files(best_result, image_edited, image_enhanced)  

        # Convert to PNG base64 for response (only if needed)
        image_edited_base64 = None
        image_without_background_base64 = None
        if self.settings.send_generated_files:
            image_edited_base64 = to_png_base64(image_edited)
            image_without_background_base64 = to_png_base64(image_enhanced)

        t2 = time.time()
        generation_time = t2 - t1

        # Clean the GPU memory
        self._clean_gpu_memory()

        response = GenerateResponse(
            generation_time=generation_time,
            ply_file_base64=best_result.ply_file if best_result else None,
            image_edited_file_base64=image_edited_base64 if self.settings.send_generated_files else None,
            image_without_background_file_base64=image_without_background_base64 if self.settings.send_generated_files else None,
        )
        return response
