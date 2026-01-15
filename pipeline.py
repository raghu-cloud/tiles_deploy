#!/usr/bin/env python3
"""
DINOv3 + Convert2.py Direct Embedding Pipeline

This script:
1. Goes through dataset images
2. Processes each image using convert2.py pipeline (rectify, contrast, crop)
3. Gets DINOv3 embedding directly from processed image (no patches)
4. Calculates class averages from image embeddings

Usage:
    python patch_embed_average.py
"""

import os
import sys
import json
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from datetime import datetime
from typing import List, Dict, Tuple
import time

# Import DINOv3 components (same as dinov3_tile_texture_pipeline.py)
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoImageProcessor
from sklearn.cluster import KMeans
from huggingface_hub import login
from dotenv import load_dotenv


load_dotenv()

class DINOv3PatchEmbeddingPipeline:
    """Simple pipeline for patch extraction and DINOv3 embedding generation"""
    
    def __init__(self, model_name="facebook/dinov3-vitl16-pretrain-lvd1689m"):
        """Initialize DINOv3 (same setup as dinov3_tile_texture_pipeline.py)"""
        print("🚀 Initializing DINOv3 Patch Embedding Pipeline...")
        
        # Authenticate with Hugging Face if token is available
        hf_token = os.environ.get('HF_TOKEN')
        if hf_token and hf_token.strip():
            try:
                login(token=hf_token, add_to_git_credential=False)
                print("✅ Successfully authenticated with Hugging Face")
            except Exception as e:
                print(f"⚠️ Failed to authenticate with Hugging Face: {e}")
        
        # Select device (GPU if available)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print(f"✓ Using Apple MPS (Metal Performance Shaders)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"✓ Using NVIDIA CUDA GPU")
        else:
            self.device = torch.device("cpu")
            print(f"⚠ Using CPU (slower)")
        
        # Load DINOv3 via Auto classes for compatibility
        print("Loading DINOv3 model...")
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        print("✅ DINOv3 model initialized")
        
        # Pipeline configuration (same as dinov3_tile_texture_pipeline.py)
        self.patch_size = 1024  # Size of square patches
        self.stride = 128      # 50% overlap
        self.batch_size = 16   # Batch size for processing
        self.use_concat_cls_mean = True  # Use CLS + mean tokens
        self.target_embedding_dim = 2048  # Final embedding dimension
        
        # Storage for results
        self.class_embeddings = {}
        self.image_embeddings = {}  # Store individual image averages
        
        print("✅ DINOv3 Pipeline initialized!")
    
    # -------------------- Convert2.py Processing Functions --------------------
    
    def to_gray(self, bgr):
        """Convert BGR image to grayscale"""
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    
    def local_contrast(self, gray, clahe_clip=2.0, clahe_grid=8, clarity=1.2, clarity_radius=1.5):
        """Local contrast = CLAHE (adaptive histogram) + 'clarity' unsharp mask."""
        # 1) CLAHE
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip),
                                tileGridSize=(int(clahe_grid), int(clahe_grid)))
        g = clahe.apply(gray)

        # 2) Unsharp (clarity)
        if clarity > 0:
            blur = cv2.GaussianBlur(g, (0, 0), sigmaX=clarity_radius, sigmaY=clarity_radius)
            g = cv2.addWeighted(g, 1.0 + clarity, blur, -clarity, 0.0)

        return g

    def global_contrast(self, gray, factor=1.4, pivot=127.5):
        """Linear global contrast around 'pivot'."""
        if abs(factor - 1.0) < 1e-6:
            return gray
        f = gray.astype(np.float32)
        f = (f - pivot) * factor + pivot
        return np.clip(f, 0, 255).astype(np.uint8)

    def rectify_tile(self, img_bgr):
        """Segment bright tile vs. dark background, then rotate/warp to top-down."""
        gray = self.to_gray(img_bgr)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        thr  = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        # Ensure tile is white in mask
        if np.mean(gray[thr > 0]) < np.mean(gray[thr == 0]):
            thr = 255 - thr

        cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            raise RuntimeError("No tile contour found")
        cnt  = max(cnts, key=cv2.contourArea)

        rect = cv2.minAreaRect(cnt)
        box  = cv2.boxPoints(rect).astype(np.float32)

        w, h = map(int, rect[1])
        if w < h:
            w, h = h, w
        dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float32)
        H   = cv2.getPerspectiveTransform(box, dst)
        warp = cv2.warpPerspective(img_bgr, H, (w, h))
        return warp

    def crop_inner(self, img, inner_margin=0.12):
        """Simple inner crop to avoid borders/bevels after rectification."""
        h, w = img.shape[:2]
        m = int(min(w, h) * inner_margin)
        return img[m:h-m, m:w-m], m

    def process_image_convert2(self, image: Image.Image):
        """Process image through convert2.py pipeline"""
        print(f"    → 🔧 CONVERT2 PIPELINE: Professional tile processing")
        
        try:
            # Convert PIL to OpenCV format
            img_array = np.array(image.convert('RGB'))
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # 1) Rectify
            print(f"    → Step 1: Rectifying and straightening tile")
            warp = self.rectify_tile(img_bgr)
            # print(f"    → Rectified size: {warp.shape[1]}×{warp.shape[0]} pixels")
            
            # 2) Grayscale + LOCAL contrast
            print(f"    → Step 2: Converting to grayscale and enhancing contrast")
            gray = self.to_gray(warp)
            gray_local = self.local_contrast(gray,
                                            clahe_clip=2.0,
                                            clahe_grid=8,
                                            clarity=1.2,
                                            clarity_radius=1.5)
            
            # 3) Optional GLOBAL contrast
            print(f"    → Step 3: Applying global contrast enhancement")
            warp_gc = self.global_contrast(gray_local, factor=1.4)
            
            # 4) Avoid borders/bevel - crop inner area
            print(f"    → Step 4: Cropping inner area to avoid borders")
            inner_gc, _ = self.crop_inner(warp_gc, inner_margin=0.12)
            print(f"    → Inner cropped size: {inner_gc.shape[1]}×{inner_gc.shape[0]} pixels")
            
            # Convert back to PIL Image
            processed_pil = Image.fromarray(warp_gc, mode='L').convert('RGB')
            
            print(f"    → ✅ Convert2 processing complete")
            return processed_pil
            
        except Exception as e:
            print(f"    → ❌ Convert2 processing failed: {e}")
            print(f"    → Falling back to original image")
            return image
    
    def generate_dinov3_embedding_direct(self, image: Image.Image) -> np.ndarray:
        """
        Generate DINOv3 embedding directly from preprocessed image (no patches)
        
        Args:
            image: PIL Image (preprocessed)
            
        Returns:
            numpy array: DINOv3 embedding
        """
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Preprocess image for DINOv3
            inputs = self.processor([image], return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate embedding
            with torch.no_grad():
                outputs = self.model(**inputs)
                last = outputs.last_hidden_state  # [1, seq_len, hidden]
                cls = last[:, 0, :]               # [1, hidden]
                
                if self.use_concat_cls_mean and last.size(1) > 1:
                    mean_tokens = last[:, 1:, :].mean(dim=1)   # [1, hidden]
                    combo = torch.cat([cls, mean_tokens], dim=1)  # [1, 2*hidden]
                else:
                    combo = cls
                
                # Trim to target dimension if needed
                if combo.size(1) >= self.target_embedding_dim:
                    combo = combo[:, :self.target_embedding_dim]
                
                # L2-normalize
                combo = F.normalize(combo, p=2, dim=1)
                
                # Convert to numpy
                embedding_array = combo.squeeze(0).detach().cpu().numpy()
                
                return embedding_array
                
        except Exception as e:
            print(f"    → DINOv3 embedding error: {e}")
            return np.zeros(self.target_embedding_dim)
    
    def generate_dinov3_embedding(self, image: Image.Image) -> np.ndarray:
        """
        Generate embedding using DINOv3 (same as dinov3_tile_texture_pipeline.py)
        
        Args:
            image: PIL Image patch
            
        Returns:
            numpy array: Embedding vector, or None if generation fails
        """
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Preprocess image
            inputs = self.processor([image], return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                last = outputs.last_hidden_state  # [1, seq_len, hidden]
                cls = last[:, 0, :]               # [1, hidden]
                
                if self.use_concat_cls_mean and last.size(1) > 1:
                    mean_tokens = last[:, 1:, :].mean(dim=1)   # [1, hidden]
                    combo = torch.cat([cls, mean_tokens], dim=1)  # [1, 2*hidden]
                else:
                    combo = cls
                
                # Trim to target dimension if needed
                if combo.size(1) >= self.target_embedding_dim:
                    combo = combo[:, :self.target_embedding_dim]
                
                # L2-normalize
                combo = F.normalize(combo, p=2, dim=1)
                
                # Convert to numpy
                embedding_array = combo.squeeze(0).detach().cpu().numpy()
                
                return embedding_array
                
        except Exception as e:
            print(f"    → DINOv3 embedding error: {e}")
            return None
    
    def process_single_image(self, image: Image.Image, image_name: str) -> np.ndarray:
        """
        Process image through convert2.py pipeline, then get DINOv3 embedding directly (no patches)
        
        Args:
            image: PIL Image
            image_name: Name for logging
            
        Returns:
            DINOv3 embedding array
        """
        print(f"  Processing {image_name}: {image.size[0]}×{image.size[1]} pixels")
        
        # Step 1: Process through convert2.py pipeline
        processed_image = self.process_image_convert2(image)
        
        # Step 2: Generate DINOv3 embedding directly from processed image
        print(f"    → Generating DINOv3 embedding from processed image")
        image_embedding = self.generate_dinov3_embedding_direct(processed_image)
        
        print(f"    → ✅ Generated DINOv3 embedding: {len(image_embedding)} dimensions")
        return image_embedding
    
    def calculate_average_embedding(self, patch_embeddings: List[np.ndarray]) -> np.ndarray:
        """
        Calculate average embedding from patch embeddings
        
        Args:
            patch_embeddings: List of embedding arrays
            
        Returns:
            Average embedding array
        """
        if not patch_embeddings:
            return np.zeros(self.target_embedding_dim)
        
        # Stack and average
        embeddings_array = np.stack(patch_embeddings)
        average_embedding = np.mean(embeddings_array, axis=0)
        
        # Normalize the average (L2 normalization like DINOv3)
        norm = np.linalg.norm(average_embedding)
        if norm > 0:
            average_embedding = average_embedding / norm
        
        return average_embedding
    
    def process_tile_class(self, class_name: str, image_paths: List[Path]) -> np.ndarray:
        """
        Process all images in a tile class and generate class-level average embedding
        
        Args:
            class_name: Name of the tile class
            image_paths: List of image file paths
            
        Returns:
            Class-level averaged embedding
        """
        print(f"\n📁 Processing tile class: {class_name} ({len(image_paths)} images)")
        
        image_embeddings = []
        
        # Initialize class storage in image_embeddings
        if class_name not in self.image_embeddings:
            self.image_embeddings[class_name] = {}
        
        # Process each image in the class
        for i, img_path in enumerate(image_paths):
            try:
                # Load image
                image = Image.open(img_path).convert('RGB')
                image_name = img_path.stem  # Get filename without extension
                
                # Process image and get DINOv3 embedding
                image_embedding = self.process_single_image(image, image_name)
                
                # Store individual image embedding
                self.image_embeddings[class_name][image_name] = image_embedding
                image_embeddings.append(image_embedding)
                
                print(f"  ✅ Image {i+1}/{len(image_paths)}: {image_name}")
                
            except Exception as e:
                print(f"  ❌ Failed to process {img_path}: {e}")
                continue
        
        # Calculate class average from image embeddings
        if image_embeddings:
            # Average all image embeddings to get class embedding
            class_embedding = np.stack(image_embeddings).mean(axis=0)
            
            # L2 normalize class embedding
            norm = np.linalg.norm(class_embedding)
            if norm > 0:
                class_embedding = class_embedding / norm
            
            # Store class embedding
            self.class_embeddings[class_name] = class_embedding
            
            print(f"✅ Class {class_name}: {len(image_embeddings)} image embeddings → class average")
            return class_embedding
        else:
            print(f"❌ No valid image embeddings for class {class_name}")
            return np.zeros(self.target_embedding_dim)
    
    def check_existing_embeddings(self, output_dir: str) -> bool:
        """Check if embeddings already exist and load them"""
        if not output_dir:
            return False
        
        output_path = Path(output_dir)
        image_embeddings_path = output_path / "patch_image_embeddings_new.npy"
        class_embeddings_path = output_path / "patch_class_embeddings_new.npy"
        
        if image_embeddings_path.exists() and class_embeddings_path.exists():
            try:
                print("📂 Found existing embeddings, loading...")
                self.image_embeddings = np.load(image_embeddings_path, allow_pickle=True).item()
                self.class_embeddings = np.load(class_embeddings_path, allow_pickle=True).item()
                
                total_images = sum(len(images) for images in self.image_embeddings.values())
                print(f"✅ Loaded existing embeddings:")
                print(f"   - {len(self.class_embeddings)} classes")
                print(f"   - {total_images} individual images")
                return True
            except Exception as e:
                print(f"⚠️ Failed to load existing embeddings: {e}")
                print("🔄 Will reprocess from scratch...")
                return False
        
        return False
    
    def compute_averages_only(self) -> Dict[str, np.ndarray]:
        """Compute class averages from existing image embeddings"""
        print("🧮 Computing class averages from existing image embeddings...")
        
        self.class_embeddings = {}
        
        for class_name, image_embeddings in self.image_embeddings.items():
            if image_embeddings:
                # Get all embeddings for this class
                embeddings_list = list(image_embeddings.values())
                
                if embeddings_list:
                    # Average all image embeddings to get class embedding
                    class_embedding = np.stack(embeddings_list).mean(axis=0)
                    
                    # L2 normalize class embedding
                    norm = np.linalg.norm(class_embedding)
                    if norm > 0:
                        class_embedding = class_embedding / norm
                    
                    # Store class embedding
                    self.class_embeddings[class_name] = class_embedding
                    
                    print(f"✅ {class_name}: {len(embeddings_list)} images → class average")
        
        print(f"📊 Computed averages for {len(self.class_embeddings)} classes")
        return self.class_embeddings
    
    def process_dataset(self, dataset_path: str, output_dir: str = None) -> Dict[str, np.ndarray]:
        """
        Process entire dataset and generate class-level embeddings
        
        Args:
            dataset_path: Path to dataset directory
            output_dir: Optional output directory for saving results
            
        Returns:
            Dictionary mapping class names to embeddings
        """
        # Check if embeddings already exist
        if output_dir and self.check_existing_embeddings(output_dir):
            print("🎯 Embeddings already exist! Computing averages only...")
            return self.compute_averages_only()
        
        # If no existing embeddings, process from scratch
        dataset_path = Path(dataset_path)
        print(f"🗂️ Processing dataset from scratch: {dataset_path}")
        print(f"🔧 Pipeline: Raw Images → Convert2.py → DINOv3 → Class Averages")
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
            print(f"💾 Output directory: {output_dir}")
        
        # Find all image classes
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        class_dirs = []
        
        # Look for directories containing images
        for item in dataset_path.iterdir():
            if item.is_dir():
                image_files = [f for f in item.iterdir() 
                             if f.is_file() and f.suffix in allowed_extensions]
                if image_files:
                    class_dirs.append((item.name, image_files))
        
        print(f"📊 Found {len(class_dirs)} tile classes")
        
        # Process each class
        start_time = time.time()
        
        for class_name, image_files in class_dirs:
            try:
                self.process_tile_class(class_name, image_files)
            except Exception as e:
                print(f"❌ Failed to process class {class_name}: {e}")
                continue
        
        elapsed_time = time.time() - start_time
        print(f"\n⏱️ Total processing time: {elapsed_time:.2f} seconds")
        print(f"📈 Processed {len(self.class_embeddings)} classes successfully")
        
        # Save results if output directory specified
        if output_dir and (self.class_embeddings or self.image_embeddings):
            self.save_embeddings(output_dir)
        
        return self.class_embeddings
    
    def save_embeddings(self, output_dir: Path):
        """Save generated embeddings and metadata"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Save class-level embeddings
        if self.class_embeddings:
            class_embeddings_path = output_dir / "patch_class_embeddings_new.npy"
            np.save(class_embeddings_path, self.class_embeddings)
            print(f"💾 Class embeddings saved to: {class_embeddings_path}")
        
        # Save individual image embeddings
        if self.image_embeddings:
            image_embeddings_path = output_dir / "patch_image_embeddings_new.npy"
            np.save(image_embeddings_path, self.image_embeddings)
            print(f"💾 Image embeddings saved to: {image_embeddings_path}")
        
        # Count total images processed
        total_images = sum(len(images) for images in self.image_embeddings.values())
        
        # Save metadata
        metadata = {
            "model_info": {
                "dinov3_model": "facebook/dinov3-vitl16-pretrain-lvd1689m",
                "embedding_dimension": self.target_embedding_dim,
                "use_concat_cls_mean": self.use_concat_cls_mean
            },
            "pipeline_config": {
                "patch_size": self.patch_size,
                "stride": self.stride,
                "overlap_ratio": 1 - (self.stride / self.patch_size)
            },
            "results": {
                "num_classes": len(self.class_embeddings),
                "num_images": total_images,
                "class_names": list(self.class_embeddings.keys()),
                "timestamp": datetime.now().isoformat()
            }
        }
        
        metadata_path = output_dir / "patch_embeddings_metadata_new.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"📋 Metadata saved to: {metadata_path}")
        print(f"📊 Summary: {len(self.class_embeddings)} classes, {total_images} individual images")
    
    def load_class_embeddings_from_file(self, embeddings_path: str) -> Dict[str, np.ndarray]:
        """Load class embeddings directly from patch_class_embeddings file"""
        try:
            embeddings_path = Path(embeddings_path)
            if embeddings_path.exists():
                class_embeddings = np.load(embeddings_path, allow_pickle=True).item()
                print(f"✅ Loaded {len(class_embeddings)} class embeddings from {embeddings_path}")
                return class_embeddings
            else:
                print(f"❌ Embeddings file not found: {embeddings_path}")
                return {}
        except Exception as e:
            print(f"❌ Failed to load embeddings from {embeddings_path}: {e}")
            return {}

    def find_similar_classes(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find most similar tile classes to a query embedding (same as query.py approach)
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top matches to return
            
        Returns:
            List of (class_name, similarity_score) tuples
        """
        # Load embeddings directly from patch_class_embeddings_graften.npy
        try:
            class_embeddings = self.load_class_embeddings_from_file("patch_embeddings/patch_class_embeddings_new.npy")
                
            if not class_embeddings:
                print("❌ No class embeddings available")
                return []
            
            similarities = []

            
            for class_name, class_embedding in class_embeddings.items():
                # Cosine similarity (both embeddings should be normalized)
                similarity = np.dot(query_embedding, class_embedding)
                similarities.append((similarity, class_name))
            
            # Sort by similarity (highest first)
            similarities.sort(reverse=True, key=lambda x: x[0])
            
            # Get top K results
            top_results = similarities[:top_k]
            
            print(f"\n🏆 TOP {top_k} MOST SIMILAR CLASSES:")
            print("-" * 50)
            
            for i, (similarity, class_name) in enumerate(top_results, 1):
                clean_name = class_name.replace('_processed', '')
                percentage = similarity * 100
                print(f"{i}. {clean_name}")
                print(f"   Similarity: {similarity:.6f} ({percentage:.2f}%)")
                
                # Interpretation (same as query.py)
                if similarity > 0.9:
                    interpretation = "Extremely similar texture"
                elif similarity > 0.8:
                    interpretation = "Very similar texture"
                elif similarity > 0.7:
                    interpretation = "Moderately similar texture"
                elif similarity > 0.6:
                    interpretation = "Somewhat similar texture"
                else:
                    interpretation = "Different texture"
                
                print(f"   Interpretation: {interpretation}")
                print()
            
            return [(class_name, similarity) for similarity, class_name in top_results]
        except Exception as e:
            print(f"❌ Failed to find similar classes: {e}")
            return []


def main():
    """Main function to run the patch embedding pipeline"""
    
    # Configuration
    dataset_path = "/Users/raghunandanvenugopal/Documents/tiles/dataset"
    output_dir = "/Users/raghunandanvenugopal/Documents/tiles/patch_embeddings"
    
    print("🚀 Starting DINOv3 + Convert2.py Direct Embedding Pipeline...")
    print("=" * 60)
    print("🔧 Pipeline: Raw Images → Convert2.py → DINOv3 → Class Averages")
    print("🎯 Using Convert2.py processing + DINOv3 ViT-Large model with 2048 dimensions")
    print("💡 No patches - direct image embeddings")
    print("=" * 60)
    
    # Initialize pipeline
    try:
        pipeline = DINOv3PatchEmbeddingPipeline()
    except Exception as e:
        print(f"❌ Failed to initialize pipeline: {e}")
        return
    
    # Process entire dataset
    class_embeddings = pipeline.process_dataset(dataset_path, output_dir)
    
    print(f"\n✅ Pipeline completed!")
    print(f"📊 Generated embeddings for {len(class_embeddings)} tile classes")
    
    # Test all images in dataset and calculate rank 1 and top 5 accuracy
    dataset_query_path = "/Users/raghunandanvenugopal/Documents/tiles/dataset"
    if os.path.exists(dataset_query_path):
        print(f"\n🔍 Testing all images in dataset: {dataset_query_path}")
        
        # Find all images in dataset
        dataset_path = Path(dataset_query_path)
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        
        all_test_images = []
        for class_dir in dataset_path.iterdir():
            if class_dir.is_dir():
                for img_file in class_dir.iterdir():
                    if img_file.is_file() and img_file.suffix in allowed_extensions:
                        all_test_images.append((img_file, class_dir.name))
        
        print(f"📊 Found {len(all_test_images)} images to test")
        
        # Initialize accuracy tracking for each class
        class_stats = {}
        for img_path, true_class in all_test_images:
            if true_class not in class_stats:
                class_stats[true_class] = {
                    'total': 0,
                    'rank1_count': 0,
                    'top5_count': 0
                }
            class_stats[true_class]['total'] += 1
        
        print(f"🧪 Testing {len(all_test_images)} images across {len(class_stats)} classes...")
        
        # Process each image
        for i, (img_path, true_class) in enumerate(all_test_images):
            try:
                print(f"🔍 [{i+1}/{len(all_test_images)}] Testing: {img_path.name} (Class: {true_class})", end=" ")
                
                query_image = Image.open(img_path)
                query_embedding = pipeline.process_single_image(query_image, img_path.stem)
                
                if query_embedding is not None:
                    similar_classes = pipeline.find_similar_classes(query_embedding, top_k=5)
                    
                    # Get predicted class names
                    predicted_classes = [cls for cls, score in similar_classes]
                    
                    # Check rank 1 (exact match at position 1)
                    if len(predicted_classes) > 0 and predicted_classes[0] == true_class:
                        class_stats[true_class]['rank1_count'] += 1
                        print("✅ Rank 1")
                    # Check top 5 (appears anywhere in top 5)
                    elif true_class in predicted_classes:
                        class_stats[true_class]['top5_count'] += 1
                        rank = predicted_classes.index(true_class) + 1
                        print(f"🟡 Top 5 (rank {rank})")
                    else:
                        print(f"❌ Not in top 5 (predicted: {predicted_classes[0] if predicted_classes else 'None'})")
                else:
                    print("❌ No embedding")
                    
            except Exception as e:
                print(f"❌ Error: {e}")
        
        # Calculate and display results
        print(f"\n📊 ACCURACY RESULTS BY CLASS:")
        print("=" * 80)
        print(f"{'Class Name':<25} {'Total':<8} {'Rank 1':<10} {'Top 5':<10} {'Rank 1 %':<12} {'Top 5 %':<12}")
        print("=" * 80)
        
        overall_total = 0
        overall_rank1 = 0
        overall_top5 = 0
        
        for class_name, stats in sorted(class_stats.items()):
            total = stats['total']
            rank1_count = stats['rank1_count']
            top5_count = stats['top5_count']
            
            rank1_pct = (rank1_count / total * 100) if total > 0 else 0
            top5_pct = (top5_count / total * 100) if total > 0 else 0
            
            print(f"{class_name:<25} {total:<8} {rank1_count:<10} {top5_count:<10} {rank1_pct:<12.1f} {top5_pct:<12.1f}")
            
            overall_total += total
            overall_rank1 += rank1_count
            overall_top5 += top5_count
        
        print("=" * 80)
        
        # Overall statistics
        overall_rank1_pct = (overall_rank1 / overall_total * 100) if overall_total > 0 else 0
        overall_top5_pct = (overall_top5 / overall_total * 100) if overall_total > 0 else 0
        overall_total_correct = overall_rank1 + overall_top5
        overall_total_pct = (overall_total_correct / overall_total * 100) if overall_total > 0 else 0
        
        print(f"{'OVERALL':<25} {overall_total:<8} {overall_rank1:<10} {overall_top5:<10} {overall_rank1_pct:<12.1f} {overall_top5_pct:<12.1f}")
        print("=" * 80)
        
        print(f"\n🎯 SUMMARY:")
        print(f"   • Total images tested: {overall_total}")
        print(f"   • Rank 1 hits: {overall_rank1} ({overall_rank1_pct:.1f}%)")
        print(f"   • Top 5 hits: {overall_top5} ({overall_top5_pct:.1f}%)")
        print(f"   • Total correct (Rank 1 + Top 5): {overall_total_correct} ({overall_total_pct:.1f}%)")
        print(f"   • Missed (not in top 5): {overall_total - overall_total_correct} ({100 - overall_total_pct:.1f}%)")
        
        # Show best and worst performing classes
        print(f"\n🏆 BEST PERFORMING CLASSES (Rank 1):")
        sorted_by_rank1 = sorted(class_stats.items(), key=lambda x: x[1]['rank1_count']/x[1]['total'], reverse=True)
        for class_name, stats in sorted_by_rank1[:3]:
            pct = (stats['rank1_count'] / stats['total'] * 100) if stats['total'] > 0 else 0
            print(f"   {class_name}: {stats['rank1_count']}/{stats['total']} ({pct:.1f}%)")
        
        print(f"\n📉 CLASSES NEEDING IMPROVEMENT (Low Rank 1):")
        for class_name, stats in sorted_by_rank1[-3:]:
            pct = (stats['rank1_count'] / stats['total'] * 100) if stats['total'] > 0 else 0
            print(f"   {class_name}: {stats['rank1_count']}/{stats['total']} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
