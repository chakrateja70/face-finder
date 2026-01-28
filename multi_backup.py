import os

from multi_store import bulk_store_multiple_videos
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import cv2
import torch
import torch.nn as nn
import numpy as np
from retinaface import RetinaFace
from facenet_pytorch import InceptionResnetV1
from numpy.linalg import norm
from pinecone import Pinecone
from dotenv import load_dotenv
import uuid
import time
from typing import List, Tuple, Optional, Dict
from collections import deque
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

load_dotenv()

# -------------------------------
# CONFIGURATION
# -------------------------------

# HYBRID MODE SETTINGS
MODE = "ultimate_search"  # Options: "store", "search", "batch_search", "multi_video_search", "ultimate_search", "bulk_store"

# For STORE mode - single video
VIDEO_PATH = "vj.mp4"

# For SEARCH mode - single person in single video
IMAGE_PATH = "vj.jpg"

# For BATCH_SEARCH mode - multiple people in ONE video
BATCH_IMAGE_PATHS = [
    "vj.jpg",
    "vd.jpg",
    "adivi.jpg"
]

# For MULTI_VIDEO_SEARCH mode - one person across MULTIPLE videos
VIDEO_PATHS = [
    "vj.mp4",
    "vv.mp4",
    "Dacoit.mp4"
]

# For ULTIMATE_SEARCH mode - MULTIPLE people across MULTIPLE videos
# Uses both BATCH_IMAGE_PATHS and VIDEO_PATHS above

# Processing Configuration
BASE_FRAME_SKIP = 30  # Process every 1 second - MORE FACES DETECTED (changed from 90)
MIN_FACE_SIZE = 80
MAX_FACE_SIZE = 800

# Quality filters
ENABLE_QUALITY_CHECKS = False
BLUR_THRESHOLD = 50.0
BRIGHTNESS_MIN = 40
BRIGHTNESS_MAX = 220

# Tracking
USE_SIMPLE_TRACKING = True
TRACKING_FRAME_WINDOW = 30
MAX_FACES_TO_COLLECT = 500  # Increased for storing all faces

# Batch processing
GPU_BATCH_SIZE = 32  # Optimized for 8GB RAM

# Search configuration
DIST_THRESHOLD = 0.50  # If still not detecting, try 0.55 or 0.60
TEMPORAL_CLUSTER_THRESHOLD = 30
TOP_K_RESULTS = 100  # Number of results to retrieve in search

# Database
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEXNAME")
VECTOR_DIM = 512

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Generate unique namespace for this video
VIDEO_NAMESPACE = f"video_{os.path.splitext(os.path.basename(VIDEO_PATH))[0]}"

print(f"⚙️  HYBRID FACE SEARCH SYSTEM")
print(f"   - Mode: {MODE.upper()}")
print(f"   - Device: {DEVICE}")
print(f"   - Video Namespace: {VIDEO_NAMESPACE}")

# -------------------------------
# UTILITY FUNCTIONS
# -------------------------------

def l2_normalize(x):
    if len(x.shape) == 1:
        return x / (norm(x) + 1e-10)
    else:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / (norms + 1e-10)

def cosine_distance(a, b):
    return 1 - np.dot(a, b)

def check_face_quality(face_img: np.ndarray) -> Tuple[bool, dict, float]:
    if not ENABLE_QUALITY_CHECKS:
        return True, {'blur': 100.0, 'brightness': 128.0, 'confidence': 1.0}, 1.0
    
    small_face = cv2.resize(face_img, (80, 80))
    gray = cv2.cvtColor(small_face, cv2.COLOR_RGB2GRAY) if len(small_face.shape) == 3 else small_face
    
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = np.mean(gray)
    confidence = 0.8
    
    quality_ok = (
        blur_score >= BLUR_THRESHOLD and
        BRIGHTNESS_MIN <= brightness <= BRIGHTNESS_MAX
    )
    
    metrics = {
        'blur': blur_score,
        'brightness': brightness,
        'confidence': confidence
    }
    
    return quality_ok, metrics, confidence


class FaceTracker:
    def __init__(self, frame_window=30):
        self.frame_window = frame_window
        self.last_detection_frame = {}
        self.unique_faces = 0
    
    def is_duplicate(self, current_frame: int, box: tuple) -> bool:
        if not USE_SIMPLE_TRACKING:
            return False
        
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        grid_key = (center_x // 100, center_y // 100)
        
        if grid_key in self.last_detection_frame:
            last_frame = self.last_detection_frame[grid_key]
            if current_frame - last_frame < self.frame_window:
                return True
        
        return False
    
    def add_face(self, frame: int, box: tuple, face_id: str):
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        grid_key = (center_x // 100, center_y // 100)
        
        self.last_detection_frame[grid_key] = frame
        self.unique_faces += 1


class TemporalClusterer:
    def __init__(self, frame_threshold=30):
        self.frame_threshold = frame_threshold
        self.detections = []
    
    def add_detection(self, frame: int, distance: float, confidence: float):
        self.detections.append((frame, distance, confidence))
    
    def get_clusters(self) -> List[Dict]:
        if not self.detections:
            return []
        
        sorted_detections = sorted(self.detections, key=lambda x: x[0])
        
        clusters = []
        current_cluster = {
            'start_frame': sorted_detections[0][0],
            'end_frame': sorted_detections[0][0],
            'distances': [sorted_detections[0][1]],
            'confidences': [sorted_detections[0][2]],
            'frames': [sorted_detections[0][0]]
        }
        
        for frame, distance, confidence in sorted_detections[1:]:
            if frame - current_cluster['end_frame'] <= self.frame_threshold:
                current_cluster['end_frame'] = frame
                current_cluster['distances'].append(distance)
                current_cluster['confidences'].append(confidence)
                current_cluster['frames'].append(frame)
            else:
                clusters.append({
                    'start_frame': current_cluster['start_frame'],
                    'end_frame': current_cluster['end_frame'],
                    'avg_distance': np.mean(current_cluster['distances']),
                    'best_distance': np.min(current_cluster['distances']),
                    'avg_confidence': np.mean(current_cluster['confidences']),
                    'count': len(current_cluster['frames']),
                    'frames': current_cluster['frames']
                })
                
                current_cluster = {
                    'start_frame': frame,
                    'end_frame': frame,
                    'distances': [distance],
                    'confidences': [confidence],
                    'frames': [frame]
                }
        
        clusters.append({
            'start_frame': current_cluster['start_frame'],
            'end_frame': current_cluster['end_frame'],
            'avg_distance': np.mean(current_cluster['distances']),
            'best_distance': np.min(current_cluster['distances']),
            'avg_confidence': np.mean(current_cluster['confidences']),
            'count': len(current_cluster['frames']),
            'frames': current_cluster['frames']
        })
        
        return clusters


class BatchFaceEncoder:
    def __init__(self, model, device, batch_size=16):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.pending_faces = []
        self.pending_metadata = []
    
    def add_face(self, face_rgb: np.ndarray, metadata: dict):
        self.pending_faces.append(face_rgb)
        self.pending_metadata.append(metadata)
    
    def process_batch(self, force=False) -> List[Tuple[np.ndarray, dict]]:
        if not force and len(self.pending_faces) < self.batch_size:
            return []
        
        if len(self.pending_faces) == 0:
            return []
        
        face_batch = np.stack([cv2.resize(f, (160, 160)) for f in self.pending_faces])
        face_tensor = torch.tensor(face_batch).permute(0, 3, 1, 2).float() / 255.0
        face_tensor = face_tensor.to(self.device)
        
        with torch.no_grad():
            embeddings = self.model(face_tensor).cpu().numpy()
        
        embeddings = l2_normalize(embeddings)
        
        results = list(zip(embeddings, self.pending_metadata))
        
        self.pending_faces = []
        self.pending_metadata = []
        
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        return results
    
    def flush(self) -> List[Tuple[np.ndarray, dict]]:
        return self.process_batch(force=True)


# -------------------------------
# INITIALIZE MODELS
# -------------------------------
print("🔧 Loading FaceNet model...")
model = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)
print(f"✅ FaceNet loaded on {DEVICE}")

print("🔌 Connecting to Pinecone...")
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)
print(f"✅ Connected to index: {PINECONE_INDEX_NAME}")


# ===============================
# MODE 3: BATCH SEARCH (Multiple People, One Video)
# ===============================

def batch_search_multiple_people():
    """
    Search for MULTIPLE people in ONE namespace (could be multiple videos).
    Now supports searching across bulk-stored videos.
    """
    print("\n" + "="*70)
    print("👥 MODE: BATCH SEARCH - Multiple People")
    print("="*70)
    
    # Ask which namespace to use
    try:
        stats = index.describe_index_stats()
        namespaces = stats.get('namespaces', {})
        
        if not namespaces:
            print(f"\n❌ ERROR: No namespaces found!")
            print(f"   Run 'bulk_store' mode first to process videos.")
            return
        
        print(f"\nAvailable namespaces:")
        ns_list = list(namespaces.keys())
        for idx, ns_name in enumerate(ns_list, 1):
            count = namespaces[ns_name].get('vector_count', 0)
            print(f"   {idx}. {ns_name} ({count} faces)")
        
        selection = input(f"\nSelect namespace (1-{len(ns_list)}) or press Enter for bulk: ").strip()
        
        if selection == "":
            search_namespace = "bulk_videos_combined"
        else:
            try:
                search_namespace = ns_list[int(selection) - 1]
            except:
                print("Invalid selection")
                return
        
        namespace_count = namespaces.get(search_namespace, {}).get('vector_count', 0)
        
        if namespace_count == 0:
            print(f"\n❌ ERROR: Namespace '{search_namespace}' is empty!")
            return
        
        print(f"\n✅ Searching in: {search_namespace} ({namespace_count} faces)")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return
    
    print(f"\n👥 Searching for {len(BATCH_IMAGE_PATHS)} people...")
    
    all_results = {}
    failed_images = []
    
    for idx, image_path in enumerate(BATCH_IMAGE_PATHS, 1):
        print(f"\n{'='*70}")
        print(f"🔍 [{idx}/{len(BATCH_IMAGE_PATHS)}] Searching: {os.path.basename(image_path)}")
        print(f"{'='*70}")
        
        # Validate image
        if not os.path.exists(image_path):
            error_msg = f"Image file not found: {image_path}"
            print(f"   ❌ ERROR: {error_msg}")
            failed_images.append({"image": image_path, "error": error_msg})
            all_results[image_path] = {"status": "error", "error": error_msg}
            continue
        
        # Load and encode reference image
        try:
            ref_emb = encode_reference_image(image_path)
        except Exception as e:
            error_msg = f"Could not detect face in image: {str(e)}"
            print(f"   ❌ ERROR: {error_msg}")
            failed_images.append({"image": image_path, "error": error_msg})
            all_results[image_path] = {"status": "error", "error": error_msg}
            continue
        
        # Search
        try:
            results = index.query(
                vector=ref_emb.tolist(),
                top_k=TOP_K_RESULTS,
                include_metadata=True,
                namespace=search_namespace
            )
        except Exception as e:
            error_msg = f"Search failed: {str(e)}"
            print(f"   ❌ ERROR: {error_msg}")
            failed_images.append({"image": image_path, "error": error_msg})
            all_results[image_path] = {"status": "error", "error": error_msg}
            continue
        
        # Filter and cluster
        matches = []
        clusterer = TemporalClusterer(frame_threshold=TEMPORAL_CLUSTER_THRESHOLD)
        
        for match in results['matches']:
            distance = 1 - match['score']
            if distance < DIST_THRESHOLD:
                confidence = match['metadata'].get('quality_confidence', 0.5)
                frame_num = match['metadata']['frame']
                clusterer.add_detection(frame_num, distance, confidence)
                matches.append({
                    'frame': frame_num,
                    'distance': distance,
                    'video': match['metadata'].get('video', 'unknown')
                })
        
        clusters = clusterer.get_clusters()
        
        # Store results
        all_results[image_path] = {
            "status": "found" if len(clusters) > 0 else "not_found",
            "matches": len(matches),
            "segments": clusters
        }
        
        # Quick display
        if len(clusters) > 0:
            print(f"   ✅ FOUND - {len(clusters)} segment(s), {len(matches)} frames")
            # Show which videos
            videos_found = set(m['video'] for m in matches)
            print(f"      Videos: {', '.join(videos_found)}")
        else:
            print(f"   ❌ NOT FOUND")
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"📊 BATCH SEARCH SUMMARY")
    print(f"{'='*70}")
    print(f"Namespace: {search_namespace}\n")
    
    found_count = sum(1 for r in all_results.values() if r["status"] == "found")
    
    for image_path, result in all_results.items():
        status_icon = "✅" if result["status"] == "found" else "❌"
        print(f"{status_icon} {os.path.basename(image_path)}")
        
        if result["status"] == "found":
            print(f"   └─ {result['matches']} matches in {len(result['segments'])} segments")
        elif result["status"] == "not_found":
            print(f"   └─ No matches found")
        else:
            print(f"   └─ Error: {result.get('error', 'Unknown')}")
    
    # Show failed images
    if failed_images:
        print(f"\n{'='*70}")
        print(f"❌ FAILED IMAGES ({len(failed_images)}):")
        print(f"{'='*70}")
        for idx, failure in enumerate(failed_images, 1):
            print(f"{idx}. {os.path.basename(failure['image'])}")
            print(f"   Error: {failure['error']}")
        print(f"{'='*70}")
    
    print(f"\n✅ Found: {found_count}/{len(BATCH_IMAGE_PATHS)} people")
    print(f"{'='*70}")


# ===============================
# MODE 4: MULTI-VIDEO SEARCH (One Person, Multiple Videos)
# ===============================

def multi_video_search_one_person():
    """
    Search for ONE person across MULTIPLE videos.
    Useful for: "Find this actor in all my movies"
    """
    print("\n" + "="*70)
    print("🎬 MODE: MULTI-VIDEO SEARCH - One Person Across Videos")
    print("="*70)
    
    print(f"\n📸 Loading reference image: {IMAGE_PATH}")
    
    try:
        ref_emb = encode_reference_image(IMAGE_PATH)
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return
    
    print(f"\n🎬 Searching across {len(VIDEO_PATHS)} videos...")
    
    all_results = {}
    
    for idx, video_path in enumerate(VIDEO_PATHS, 1):
        print(f"\n{'='*70}")
        print(f"🔍 [{idx}/{len(VIDEO_PATHS)}] Searching: {video_path}")
        print(f"{'='*70}")
        
        video_namespace = f"video_{os.path.splitext(os.path.basename(video_path))[0]}"
        
        # Check if video is stored
        try:
            stats = index.describe_index_stats()
            namespace_count = stats.get('namespaces', {}).get(video_namespace, {}).get('vector_count', 0)
            
            if namespace_count == 0:
                print(f"   ⚠️  Video not stored - skipping")
                all_results[video_path] = {"status": "not_stored"}
                continue
            
            print(f"   Database: {namespace_count} faces")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            all_results[video_path] = {"status": "error", "message": str(e)}
            continue
        
        # Get FPS
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        # Search
        results = index.query(
            vector=ref_emb.tolist(),
            top_k=TOP_K_RESULTS,
            include_metadata=True,
            namespace=video_namespace
        )
        
        # Filter and cluster
        matches = []
        clusterer = TemporalClusterer(frame_threshold=TEMPORAL_CLUSTER_THRESHOLD)
        
        for match in results['matches']:
            distance = 1 - match['score']
            if distance < DIST_THRESHOLD:
                confidence = match['metadata'].get('quality_confidence', 0.5)
                frame_num = match['metadata']['frame']
                clusterer.add_detection(frame_num, distance, confidence)
                matches.append({
                    'frame': frame_num,
                    'distance': distance,
                    'confidence': confidence
                })
        
        clusters = clusterer.get_clusters()
        
        # Store results
        all_results[video_path] = {
            "status": "found" if len(clusters) > 0 else "not_found",
            "matches": len(matches),
            "segments": clusters,
            "fps": fps
        }
        
        # Quick display
        if len(clusters) > 0:
            print(f"   ✅ FOUND - {len(clusters)} segment(s)")
            for i, cluster in enumerate(clusters, 1):
                start_sec = cluster['start_frame'] / fps
                end_sec = cluster['end_frame'] / fps
                print(f"      Segment {i}: {start_sec:.1f}s - {end_sec:.1f}s")
        else:
            print(f"   ❌ NOT FOUND")
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"📊 MULTI-VIDEO SEARCH SUMMARY")
    print(f"{'='*70}")
    print(f"Person: {IMAGE_PATH}\n")
    
    found_count = sum(1 for r in all_results.values() if r["status"] == "found")
    
    for video_path, result in all_results.items():
        status_icon = "✅" if result["status"] == "found" else "❌"
        video_name = os.path.basename(video_path)
        
        print(f"{status_icon} {video_name}")
        
        if result["status"] == "found":
            for i, cluster in enumerate(result["segments"], 1):
                start_sec = cluster['start_frame'] / result['fps']
                end_sec = cluster['end_frame'] / result['fps']
                best_dist = cluster['best_distance']
                print(f"   └─ Segment {i}: {start_sec:.1f}s - {end_sec:.1f}s (distance: {best_dist:.3f})")
        elif result["status"] == "not_found":
            print(f"   └─ No matches found")
        elif result["status"] == "not_stored":
            print(f"   └─ Video not in database (run store mode first)")
        else:
            print(f"   └─ Error: {result.get('message', 'Unknown')}")
        print()
    
    print(f"{'='*70}")
    print(f"✅ Found in: {found_count}/{len(VIDEO_PATHS)} videos")
    print(f"❌ Not found in: {len(VIDEO_PATHS) - found_count}/{len(VIDEO_PATHS)} videos")
    print(f"{'='*70}")


# ===============================
# MODE 5: ULTIMATE SEARCH (Multiple People × Multiple Videos)
# ===============================

def ultimate_search():
    """
    Search for MULTIPLE people across MULTIPLE videos.
    The ultimate search mode!
    """
    print("\n" + "="*70)
    print("🚀 MODE: ULTIMATE SEARCH - Multiple People × Multiple Videos")
    print("="*70)
    
    print(f"\n📊 Search Configuration:")
    print(f"   - People: {len(BATCH_IMAGE_PATHS)}")
    print(f"   - Videos: {len(VIDEO_PATHS)}")
    print(f"   - Total searches: {len(BATCH_IMAGE_PATHS) * len(VIDEO_PATHS)}")
    
    # Master results storage
    master_results = {}
    
    # Search each person
    for person_idx, image_path in enumerate(BATCH_IMAGE_PATHS, 1):
        print(f"\n{'#'*70}")
        print(f"👤 PERSON [{person_idx}/{len(BATCH_IMAGE_PATHS)}]: {os.path.basename(image_path)}")
        print(f"{'#'*70}")
        
        # Load reference image
        try:
            ref_emb = encode_reference_image(image_path)
        except Exception as e:
            print(f"❌ Error loading image: {e}")
            master_results[image_path] = {"error": str(e)}
            continue
        
        person_results = {}
        
        # Search across all videos
        for video_idx, video_path in enumerate(VIDEO_PATHS, 1):
            print(f"\n  🎬 [{video_idx}/{len(VIDEO_PATHS)}] Searching: {os.path.basename(video_path)}")
            
            video_namespace = f"video_{os.path.splitext(os.path.basename(video_path))[0]}"
            
            # Check if stored
            try:
                stats = index.describe_index_stats()
                namespace_count = stats.get('namespaces', {}).get(video_namespace, {}).get('vector_count', 0)
                
                if namespace_count == 0:
                    print(f"     ⚠️  Not stored - skipping")
                    person_results[video_path] = {"status": "not_stored"}
                    continue
            except Exception as e:
                print(f"     ❌ Error: {e}")
                person_results[video_path] = {"status": "error", "message": str(e)}
                continue
            
            # Get FPS
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            
            # Search
            results = index.query(
                vector=ref_emb.tolist(),
                top_k=TOP_K_RESULTS,
                include_metadata=True,
                namespace=video_namespace
            )
            
            # Filter and cluster
            matches = []
            clusterer = TemporalClusterer(frame_threshold=TEMPORAL_CLUSTER_THRESHOLD)
            
            for match in results['matches']:
                distance = 1 - match['score']
                if distance < DIST_THRESHOLD:
                    confidence = match['metadata'].get('quality_confidence', 0.5)
                    frame_num = match['metadata']['frame']
                    clusterer.add_detection(frame_num, distance, confidence)
                    matches.append({'frame': frame_num, 'distance': distance})
            
            clusters = clusterer.get_clusters()
            
            # Store results
            person_results[video_path] = {
                "status": "found" if len(clusters) > 0 else "not_found",
                "matches": len(matches),
                "segments": clusters,
                "fps": fps
            }
            
            # Quick display
            if len(clusters) > 0:
                print(f"     ✅ FOUND - {len(clusters)} segment(s)")
            else:
                print(f"     ❌ NOT FOUND")
        
        master_results[image_path] = person_results
    
    # ===============================
    # ULTIMATE SUMMARY
    # ===============================
    print(f"\n{'='*70}")
    print(f"🏆 ULTIMATE SEARCH RESULTS")
    print(f"{'='*70}\n")
    
    # Summary table
    print(f"{'Person':<25} | {'Videos Found':<15} | {'Total Segments'}")
    print(f"{'-'*25}-+-{'-'*15}-+-{'-'*15}")
    
    for image_path, video_results in master_results.items():
        if "error" in video_results:
            print(f"{os.path.basename(image_path):<25} | {'ERROR':<15} | -")
            continue
        
        found_in = sum(1 for r in video_results.values() if r.get("status") == "found")
        total_segments = sum(len(r.get("segments", [])) for r in video_results.values())
        
        print(f"{os.path.basename(image_path):<25} | {found_in}/{len(VIDEO_PATHS):<14} | {total_segments}")
    
    # Detailed results
    print(f"\n{'='*70}")
    print(f"📋 DETAILED RESULTS")
    print(f"{'='*70}\n")
    
    for image_path, video_results in master_results.items():
        print(f"👤 {os.path.basename(image_path)}")
        print(f"   {'-'*60}")
        
        if "error" in video_results:
            print(f"   ❌ Error: {video_results['error']}\n")
            continue
        
        for video_path, result in video_results.items():
            video_name = os.path.basename(video_path)
            status = result.get("status", "unknown")
            
            if status == "found":
                print(f"   ✅ {video_name}")
                for i, cluster in enumerate(result["segments"], 1):
                    start_sec = cluster['start_frame'] / result['fps']
                    end_sec = cluster['end_frame'] / result['fps']
                    print(f"      └─ Segment {i}: {start_sec:.1f}s - {end_sec:.1f}s")
            elif status == "not_found":
                print(f"   ❌ {video_name} - Not found")
            elif status == "not_stored":
                print(f"   ⚠️  {video_name} - Not in database")
        
        print()
    
    print(f"{'='*70}")

# ===============================
# MODE 6: BULK STORE (Store Multiple Videos in ONE Namespace)
# ===============================

def bulk_store_multiple_videos_single_namespace():
    """
    Process and store MULTIPLE videos in ONE shared namespace.
    All faces from all videos go into the same database for unified searching.
    """
    print("\n" + "="*70)
    print("📦 MODE: BULK STORE - All Videos in Single Namespace")
    print("="*70)
    
    # Single namespace for ALL videos
    BULK_NAMESPACE = "bulk_videos_combined"
    
    print(f"\n🎬 Processing {len(VIDEO_PATHS)} videos into namespace: {BULK_NAMESPACE}")
    
    # Check if namespace already exists
    try:
        stats = index.describe_index_stats()
        namespace_count = stats.get('namespaces', {}).get(BULK_NAMESPACE, {}).get('vector_count', 0)
        
        if namespace_count > 0:
            print(f"\n⚠️  WARNING: Namespace '{BULK_NAMESPACE}' already contains {namespace_count} faces!")
            response = input("   Do you want to (o)verwrite, (a)ppend, or (c)ancel? [o/a/c]: ").lower().strip()
            
            if response == 'c':
                print("   ❌ Cancelled by user")
                return
            elif response == 'o':
                print(f"   🗑️  Clearing existing data...")
                index.delete(delete_all=True, namespace=BULK_NAMESPACE)
                print(f"   ✅ Namespace cleared")
            elif response == 'a':
                print(f"   ➕ Appending to existing {namespace_count} faces")
            else:
                print(f"   Invalid input, cancelling...")
                return
    except Exception as e:
        print(f"   ℹ️  Namespace is new or empty: {e}")
    
    # Summary tracking
    bulk_results = {}
    failed_videos = []
    total_start_time = time.time()
    
    # Shared batch encoder across ALL videos
    batch_vectors = []
    BATCH_SIZE = 100
    batch_encoder = BatchFaceEncoder(model, DEVICE, GPU_BATCH_SIZE)
    
    total_faces_collected = 0
    total_faces_skipped = 0
    
    for video_idx, video_path in enumerate(VIDEO_PATHS, 1):
        print(f"\n{'='*70}")
        print(f"🎬 VIDEO [{video_idx}/{len(VIDEO_PATHS)}]: {os.path.basename(video_path)}")
        print(f"{'='*70}")
        
        # Validate video file
        if not os.path.exists(video_path):
            error_msg = f"File not found: {video_path}"
            print(f"   ❌ ERROR: {error_msg}")
            failed_videos.append({"video": video_path, "error": error_msg})
            bulk_results[video_path] = {"status": "error", "error": error_msg}
            continue
        
        # Try to open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            error_msg = f"Could not open video: {video_path}"
            print(f"   ❌ ERROR: {error_msg}")
            cap.release()
            failed_videos.append({"video": video_path, "error": error_msg})
            bulk_results[video_path] = {"status": "error", "error": error_msg}
            continue
        
        # Get video info
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        if total_frames == 0 or fps == 0:
            error_msg = f"Invalid video properties: {video_path}"
            print(f"   ❌ ERROR: {error_msg}")
            cap.release()
            failed_videos.append({"video": video_path, "error": error_msg})
            bulk_results[video_path] = {"status": "error", "error": error_msg}
            continue
        
        print(f"📊 Video Info:")
        print(f"   - Duration: {duration:.1f}s | FPS: {fps:.1f} | Frames: {total_frames}")
        
        # Process video
        frame_count = 0
        faces_collected_this_video = 0
        faces_skipped_this_video = 0
        tracker = FaceTracker(frame_window=TRACKING_FRAME_WINDOW)
        
        video_start_time = time.time()
        face_detected_at_least_once = False
        
        print(f"   🔄 Extracting faces...")
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Frame skip
                if frame_count % BASE_FRAME_SKIP != 0:
                    continue
                
                # Progress (every 20%)
                if frame_count % max(1, total_frames // 5) == 0:
                    progress = (frame_count / total_frames) * 100
                    elapsed = time.time() - video_start_time
                    print(f"      {progress:.0f}% | Faces: {faces_collected_this_video} | Time: {elapsed:.0f}s")
                
                # Face detection
                try:
                    detections = RetinaFace.detect_faces(frame, threshold=0.5)
                    
                    if not isinstance(detections, dict):
                        continue
                    
                    if len(detections) > 0:
                        face_detected_at_least_once = True
                    
                    for face_id, face_data in detections.items():
                        x1, y1, x2, y2 = face_data["facial_area"]
                        face_w, face_h = x2 - x1, y2 - y1
                        
                        if face_w < MIN_FACE_SIZE or face_h < MIN_FACE_SIZE:
                            faces_skipped_this_video += 1
                            continue
                        
                        h, w, _ = frame.shape
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        
                        if x2 <= x1 or y2 <= y1:
                            continue
                        
                        box = (x1, y1, x2, y2)
                        
                        if tracker.is_duplicate(frame_count, box):
                            faces_skipped_this_video += 1
                            continue
                        
                        face = frame[y1:y2, x1:x2]
                        if face.size == 0:
                            continue
                        
                        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                        
                        quality_ok, _, confidence = check_face_quality(face_rgb)
                        if not quality_ok:
                            faces_skipped_this_video += 1
                            continue
                        
                        unique_id = str(uuid.uuid4())
                        tracker.add_face(frame_count, box, unique_id)
                        
                        # Include video name in metadata
                        metadata = {
                            "id": unique_id,
                            "frame": frame_count,
                            "timestamp": float(frame_count / fps),
                            "video": os.path.basename(video_path),  # Track which video
                            "video_full_path": video_path,
                            "quality_confidence": float(confidence)
                        }
                        
                        batch_encoder.add_face(face_rgb, metadata)
                        
                        # Process batch
                        encoded = batch_encoder.process_batch(force=False)
                        for emb, meta in encoded:
                            faces_collected_this_video += 1
                            total_faces_collected += 1
                            batch_vectors.append((meta["id"], emb.tolist(), meta))
                            
                            # Upload to SINGLE namespace
                            if len(batch_vectors) >= BATCH_SIZE:
                                index.upsert(vectors=batch_vectors, namespace=BULK_NAMESPACE)
                                batch_vectors = []
                        
                        if total_faces_collected >= MAX_FACES_TO_COLLECT:
                            print(f"\n      ⚠️  Reached global max face limit ({MAX_FACES_TO_COLLECT})")
                            break
                
                except Exception as e:
                    print(f"      ⚠️  Frame {frame_count} error: {e}")
                    continue
                
                if total_faces_collected >= MAX_FACES_TO_COLLECT:
                    break
        
        except Exception as e:
            error_msg = f"Processing error: {str(e)}"
            print(f"   ❌ ERROR: {error_msg}")
            cap.release()
            failed_videos.append({"video": video_path, "error": error_msg})
            bulk_results[video_path] = {"status": "error", "error": error_msg}
            continue
        
        cap.release()
        
        video_time = time.time() - video_start_time
        total_faces_skipped += faces_skipped_this_video
        
        # Check if NO faces were detected at all
        if not face_detected_at_least_once:
            error_msg = f"No faces detected in entire video"
            print(f"   ⚠️  WARNING: {error_msg}")
            failed_videos.append({"video": video_path, "error": error_msg})
            bulk_results[video_path] = {"status": "warning", "faces": 0, "time": video_time, "error": error_msg}
        else:
            bulk_results[video_path] = {
                "status": "success",
                "faces": faces_collected_this_video,
                "skipped": faces_skipped_this_video,
                "time": video_time
            }
            print(f"\n   ✅ Extracted {faces_collected_this_video} faces in {video_time:.1f}s")
        
        if total_faces_collected >= MAX_FACES_TO_COLLECT:
            print(f"\n⚠️  Reached global limit - stopping batch processing")
            break
    
    # Flush remaining faces
    print(f"\n🔄 Uploading final batch...")
    encoded = batch_encoder.flush()
    for emb, meta in encoded:
        total_faces_collected += 1
        batch_vectors.append((meta["id"], emb.tolist(), meta))
    
    if batch_vectors:
        index.upsert(vectors=batch_vectors, namespace=BULK_NAMESPACE)
        print(f"   ✅ Uploaded {len(batch_vectors)} final faces")
    
    total_time = time.time() - total_start_time
    
    # ===============================
    # FINAL SUMMARY
    # ===============================
    print(f"\n{'='*70}")
    print(f"📊 BULK STORAGE SUMMARY")
    print(f"{'='*70}")
    print(f"Namespace: {BULK_NAMESPACE}\n")
    
    success_count = sum(1 for r in bulk_results.values() if r["status"] == "success")
    error_count = len(failed_videos)
    
    print(f"{'Video':<35} | {'Status':<15} | {'Faces':<10}")
    print(f"{'-'*35}-+-{'-'*15}-+-{'-'*10}")
    
    for video_path, result in bulk_results.items():
        video_name = os.path.basename(video_path)[:33]
        status = result["status"]
        
        if status == "success":
            print(f"{video_name:<35} | {'✅ Success':<15} | {result['faces']:<10}")
        elif status == "warning":
            print(f"{video_name:<35} | {'⚠️  No Faces':<15} | {result['faces']:<10}")
        else:
            print(f"{video_name:<35} | {'❌ Failed':<15} | {'-':<10}")
    
    print(f"\n{'='*70}")
    print(f"✅ Successful: {success_count}/{len(VIDEO_PATHS)} videos")
    print(f"📊 Total faces stored: {total_faces_collected:,}")
    print(f"⏱️  Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"💾 Namespace: {BULK_NAMESPACE}")
    
    # Show failed videos prominently
    if failed_videos:
        print(f"\n{'='*70}")
        print(f"❌ FAILED VIDEOS ({len(failed_videos)}):")
        print(f"{'='*70}")
        for idx, failure in enumerate(failed_videos, 1):
            print(f"{idx}. {os.path.basename(failure['video'])}")
            print(f"   Error: {failure['error']}")
        print(f"{'='*70}")
    else:
        print(f"\n✅ All videos processed successfully!")
    
    print(f"{'='*70}")

# ===============================
# HELPER FUNCTION
# ===============================

def encode_reference_image(image_path: str) -> np.ndarray:
    """Load and encode a reference image into embedding."""
    ref_img = cv2.imread(image_path)
    if ref_img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    
    ref_img_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    ref_faces = RetinaFace.detect_faces(ref_img_rgb, threshold=0.5)
    
    if not isinstance(ref_faces, dict) or len(ref_faces) == 0:
        raise ValueError(f"No faces detected in: {image_path}")
    
    if len(ref_faces) > 1:
        largest_face_key = max(ref_faces.keys(), 
                              key=lambda k: (ref_faces[k]['facial_area'][2] - ref_faces[k]['facial_area'][0]) * 
                                           (ref_faces[k]['facial_area'][3] - ref_faces[k]['facial_area'][1]))
        ref_face_data = ref_faces[largest_face_key]
    else:
        ref_face_data = list(ref_faces.values())[0]
    
    x1, y1, x2, y2 = ref_face_data["facial_area"]
    ref_face = ref_img_rgb[y1:y2, x1:x2]
    ref_face = cv2.resize(ref_face, (160, 160))
    
    ref_tensor = (
        torch.tensor(ref_face)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0) / 255.0
    ).to(DEVICE)
    
    with torch.no_grad():
        ref_emb = model(ref_tensor).cpu().numpy()[0]
    
    return l2_normalize(ref_emb)


# ===============================
# MODE 1: STORE ALL FACES
# ===============================

def store_all_faces_from_video():
    """
    Process video and store ALL detected faces in Pinecone.
    This only needs to be done ONCE per video.
    """
    print("\n" + "="*70)
    print("📦 MODE: STORE ALL FACES")
    print("="*70)
    
    print(f"\n🎬 Processing video: {VIDEO_PATH}")
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"📊 Video Info:")
    print(f"   - Duration: {duration:.1f}s")
    print(f"   - FPS: {fps:.1f}")
    print(f"   - Total frames: {total_frames}")
    print(f"   - Frame skip: Every {BASE_FRAME_SKIP} frames")
    print(f"   - Namespace: {VIDEO_NAMESPACE}")
    
    # Check if namespace already has data
    try:
        stats = index.describe_index_stats()
        namespace_count = stats.get('namespaces', {}).get(VIDEO_NAMESPACE, {}).get('vector_count', 0)
        
        if namespace_count > 0:
            print(f"\n⚠️  WARNING: Namespace '{VIDEO_NAMESPACE}' already contains {namespace_count} faces!")
            response = input("   Do you want to (o)verwrite, (s)kip, or (c)ancel? [o/s/c]: ").lower()
            
            if response == 'c':
                print("   ❌ Cancelled by user")
                cap.release()
                return
            elif response == 'o':
                print(f"   🗑️  Clearing existing data...")
                index.delete(delete_all=True, namespace=VIDEO_NAMESPACE)
                print(f"   ✅ Namespace cleared")
            elif response == 's':
                print(f"   ⏭️  Skipping storage, namespace already populated")
                cap.release()
                return
    except Exception as e:
        print(f"   ℹ️  Could not check namespace status: {e}")
    
    # Initialize processing
    frame_count = 0
    frames_processed = 0
    faces_collected = 0
    faces_skipped_quality = 0
    faces_skipped_duplicate = 0
    
    batch_vectors = []
    BATCH_SIZE = 100
    
    tracker = FaceTracker(frame_window=TRACKING_FRAME_WINDOW)
    batch_encoder = BatchFaceEncoder(model, DEVICE, GPU_BATCH_SIZE)
    
    start_time = time.time()
    last_progress_time = start_time
    
    print(f"\n🔄 Processing video and storing ALL faces...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Skip frames based on BASE_FRAME_SKIP
        if frame_count % BASE_FRAME_SKIP != 0:
            continue
        
        frames_processed += 1
        
        # Progress update
        current_time = time.time()
        if current_time - last_progress_time >= 2.0:
            progress = (frame_count / total_frames) * 100
            elapsed = current_time - start_time
            fps_processing = frame_count / elapsed if elapsed > 0 else 0
            eta_seconds = (total_frames - frame_count) / fps_processing if fps_processing > 0 else 0
            
            print(f"⏳ Progress: {progress:.1f}% | Frame {frame_count}/{total_frames} | "
                  f"Processed: {frames_processed} | Faces: {faces_collected} | "
                  f"ETA: {eta_seconds:.0f}s")
            last_progress_time = current_time
        
        # Face detection
        detections = RetinaFace.detect_faces(frame, threshold=0.5)
        if not isinstance(detections, dict):
            continue
        
        for face_id, face_data in detections.items():
            x1, y1, x2, y2 = face_data["facial_area"]
            face_w, face_h = x2 - x1, y2 - y1
            
            if face_w < MIN_FACE_SIZE or face_h < MIN_FACE_SIZE or \
               face_w > MAX_FACE_SIZE or face_h > MAX_FACE_SIZE:
                continue
            
            h, w, _ = frame.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            box = (x1, y1, x2, y2)
            
            if tracker.is_duplicate(frame_count, box):
                faces_skipped_duplicate += 1
                continue
            
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue
            
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            
            quality_ok, quality_metrics, confidence = check_face_quality(face_rgb)
            if not quality_ok:
                faces_skipped_quality += 1
                continue
            
            unique_id = str(uuid.uuid4())
            tracker.add_face(frame_count, box, unique_id)
            
            # Store metadata (NO comparison here!)
            metadata = {
                "id": unique_id,
                "frame": frame_count,
                "timestamp": float(frame_count / fps),
                "video": VIDEO_PATH,
                "quality_confidence": float(confidence)
            }
            batch_encoder.add_face(face_rgb, metadata)
            
            # Process batch
            encoded_faces = batch_encoder.process_batch(force=False)
            
            for emb, meta in encoded_faces:
                faces_collected += 1
                batch_vectors.append((meta["id"], emb.tolist(), meta))
                
                # Upload in batches
                if len(batch_vectors) >= BATCH_SIZE:
                    index.upsert(vectors=batch_vectors, namespace=VIDEO_NAMESPACE)
                    batch_vectors = []
            
            if faces_collected >= MAX_FACES_TO_COLLECT:
                print(f"\n⚠️  Reached max face limit ({MAX_FACES_TO_COLLECT})")
                break
        
        if faces_collected >= MAX_FACES_TO_COLLECT:
            break
    
    # Flush remaining faces
    print("\n🔄 Processing remaining faces...")
    encoded_faces = batch_encoder.flush()
    
    for emb, meta in encoded_faces:
        faces_collected += 1
        batch_vectors.append((meta["id"], emb.tolist(), meta))
    
    if len(batch_vectors) > 0:
        print(f"📤 Uploading final batch...")
        index.upsert(vectors=batch_vectors, namespace=VIDEO_NAMESPACE)
    
    cap.release()
    
    processing_time = time.time() - start_time
    
    print(f"\n✅ Storage complete!")
    print(f"   - Total frames: {total_frames}")
    print(f"   - Frames processed: {frames_processed}")
    print(f"   - Faces stored: {faces_collected}")
    print(f"   - Faces skipped (quality): {faces_skipped_quality}")
    print(f"   - Faces skipped (duplicates): {faces_skipped_duplicate}")
    print(f"   - Processing time: {processing_time:.1f}s")
    print(f"   - Speed: {frame_count/processing_time:.1f} FPS")
    print(f"\n💾 All faces stored in namespace: {VIDEO_NAMESPACE}")
    print(f"   You can now search for ANY person using 'search' mode!")


# ===============================
# MODE 2: SEARCH FOR PERSON
# ===============================

def search_for_person_in_stored_faces():
    """
    Search for a specific person in previously stored faces.
    This is INSTANT - no video processing needed!
    """
    print("\n" + "="*70)
    print("🔍 MODE: SEARCH FOR PERSON")
    print("="*70)
    
    # Check if namespace exists and has data
    try:
        stats = index.describe_index_stats()
        namespace_count = stats.get('namespaces', {}).get(VIDEO_NAMESPACE, {}).get('vector_count', 0)
        
        if namespace_count == 0:
            print(f"\n❌ ERROR: No faces found in namespace '{VIDEO_NAMESPACE}'")
            print(f"   Please run in 'store' mode first to process the video.")
            return
        
        print(f"\n📊 Database Info:")
        print(f"   - Namespace: {VIDEO_NAMESPACE}")
        print(f"   - Stored faces: {namespace_count}")
    except Exception as e:
        print(f"\n❌ ERROR: Could not access namespace: {e}")
        return
    
    # Load reference image
    print(f"\n📸 Loading reference image: {IMAGE_PATH}")
    ref_img = cv2.imread(IMAGE_PATH)
    if ref_img is None:
        raise FileNotFoundError(f"Could not load reference image: {IMAGE_PATH}")
    
    ref_img_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    ref_faces = RetinaFace.detect_faces(ref_img_rgb, threshold=0.5)
    
    if not isinstance(ref_faces, dict) or len(ref_faces) == 0:
        raise ValueError(f"No faces detected in reference image: {IMAGE_PATH}")
    
    if len(ref_faces) > 1:
        print(f"⚠️  Found {len(ref_faces)} faces. Using largest face.")
        largest_face_key = max(ref_faces.keys(), 
                              key=lambda k: (ref_faces[k]['facial_area'][2] - ref_faces[k]['facial_area'][0]) * 
                                           (ref_faces[k]['facial_area'][3] - ref_faces[k]['facial_area'][1]))
        ref_face_data = ref_faces[largest_face_key]
    else:
        ref_face_data = list(ref_faces.values())[0]
    
    x1, y1, x2, y2 = ref_face_data["facial_area"]
    ref_face = ref_img_rgb[y1:y2, x1:x2]
    ref_face = cv2.resize(ref_face, (160, 160))
    
    ref_tensor = (
        torch.tensor(ref_face)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0) / 255.0
    ).to(DEVICE)
    
    with torch.no_grad():
        ref_emb = model(ref_tensor).cpu().numpy()[0]
    ref_emb = l2_normalize(ref_emb)
    print(f"✅ Reference face encoded")
    
    # Search in Pinecone
    print(f"\n🔍 Searching for matches in database...")
    search_start = time.time()
    
    results = index.query(
        vector=ref_emb.tolist(),
        top_k=TOP_K_RESULTS,
        include_metadata=True,
        namespace=VIDEO_NAMESPACE
    )
    
    search_time = time.time() - search_start
    print(f"✅ Search completed in {search_time:.2f}s")
    
    # Get video info for timestamp conversion
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    # Filter matches and cluster
    all_matches = []
    clusterer = TemporalClusterer(frame_threshold=TEMPORAL_CLUSTER_THRESHOLD)
    
    for match in results['matches']:
        distance = 1 - match['score']
        if distance < DIST_THRESHOLD:
            confidence = match['metadata'].get('quality_confidence', 0.5)
            frame_num = match['metadata']['frame']
            
            clusterer.add_detection(frame_num, distance, confidence)
            all_matches.append({
                'frame': frame_num,
                'distance': distance,
                'similarity': match['score'],
                'confidence': confidence,
                'metadata': match['metadata']
            })
    
    clusters = clusterer.get_clusters()
    
    # Display results
    print(f"\n📊 Search Results:")
    print(f"   - Matching frames: {len(all_matches)}")
    print(f"   - Appearance segments: {len(clusters)}")
    
    print("\n" + "="*70)
    
    if len(clusters) > 0:
        print("✅ RESULT: Person IS PRESENT in the video")
        print(f"\n🎯 Found {len(clusters)} appearance segment(s):\n")
        
        for i, cluster in enumerate(clusters, 1):
            start_time_sec = cluster['start_frame'] / fps
            end_time_sec = cluster['end_frame'] / fps
            duration_sec = end_time_sec - start_time_sec
            
            confidence_pct = cluster['avg_confidence'] * 100
            match_quality = "STRONG" if cluster['best_distance'] < 0.30 else "GOOD"
            
            print(f"   Segment {i}:")
            print(f"      📍 Time: {start_time_sec:.2f}s - {end_time_sec:.2f}s (duration: {duration_sec:.2f}s)")
            print(f"      🎞️  Frames: {cluster['start_frame']} - {cluster['end_frame']}")
            print(f"      🎯 Best distance: {cluster['best_distance']:.4f}")
            print(f"      📊 Avg distance: {cluster['avg_distance']:.4f}")
            print(f"      ⭐ Confidence: {confidence_pct:.1f}%")
            print(f"      🔢 Detections: {cluster['count']}")
            print(f"      💪 Quality: {match_quality}")
            print()
        
        best_cluster = min(clusters, key=lambda c: c['best_distance'])
        print(f"🏆 Best Match Summary:")
        print(f"   - Timestamp: {best_cluster['start_frame'] / fps:.2f}s")
        print(f"   - Frame: {best_cluster['start_frame']}")
        print(f"   - Distance: {best_cluster['best_distance']:.4f}")
        print(f"   - Confidence: {best_cluster['avg_confidence']*100:.1f}%")
        
    else:
        print("❌ RESULT: Person NOT PRESENT in the video")
        print(f"   (No matches below threshold {DIST_THRESHOLD})")
        
        if all_matches:
            closest = min(all_matches, key=lambda x: x['distance'])
            print(f"\n   💡 Closest match: frame {closest['frame']} (distance {closest['distance']:.4f})")
    
    print("="*70)


# ===============================
# MAIN EXECUTION
# ===============================

if __name__ == "__main__":
    print("\n🚀 HYBRID FACE RECOGNITION SYSTEM")
    print("="*70)
    
    if MODE == "store":
        store_all_faces_from_video()
        print("\n💡 Next steps:")
        print("   1. Change MODE to 'search', 'batch_search', 'multi_video_search', or 'ultimate_search'")
        print("   2. Set appropriate IMAGE_PATH / BATCH_IMAGE_PATHS / VIDEO_PATHS")
        print("   3. Run the script again - search will be INSTANT!")
        
    elif MODE == "search":
        search_for_person_in_stored_faces()
        print("\n💡 Want to search for another person?")
        print("   - Change IMAGE_PATH and run again")
        print("   - Or try batch_search for multiple people!")
        
    elif MODE == "batch_search":
        batch_search_multiple_people()
        print("\n💡 Searched multiple people in one video!")
        print("   - To search across multiple videos, try 'ultimate_search' mode")
        
    elif MODE == "multi_video_search":
        multi_video_search_one_person()
        print("\n💡 Searched one person across multiple videos!")
        print("   - To search multiple people, try 'ultimate_search' mode")
        
    elif MODE == "ultimate_search":
        ultimate_search()
        print("\n💡 Ultimate search complete!")
        print("   - Searched all people across all videos")

    elif MODE == "bulk_store":
        bulk_store_multiple_videos()
        print("\n💡 Bulk storage complete!")
        print("   - All videos now searchable")
        print("   - Try 'ultimate_search' to find people across all videos")

    else:
        print(f"❌ ERROR: Invalid MODE '{MODE}'")
        print("   Valid options: 'store', 'search', 'batch_search', 'multi_video_search', 'ultimate_search', 'bulk_store'")
    
    print("\n✨ Complete!")