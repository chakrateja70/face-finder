import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import cv2
import torch
import numpy as np
from retinaface import RetinaFace
from facenet_pytorch import InceptionResnetV1
from numpy.linalg import norm
from pinecone import Pinecone
from dotenv import load_dotenv
import uuid
import time
from typing import List, Tuple, Dict
from pathlib import Path
import warnings
import sys
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

load_dotenv()

# -------------------------------
# CONFIGURATION
# -------------------------------

# File Paths
IMAGE_PATH = "gundu.JPG"
VIDEO_PATH = "bahu.mp4"

# Processing Settings (OPTIMIZED FOR SPEED)
BASE_FRAME_SKIP = 50  # Process every ~1.6 seconds at 30fps
DIST_THRESHOLD = 0.50
EARLY_EXIT_THRESHOLD = 0.30
MIN_FACE_SIZE = 80
MAX_FACE_SIZE = 800

# Quality Filters (Disabled for speed)
ENABLE_QUALITY_CHECKS = False
BLUR_THRESHOLD = 50.0
BRIGHTNESS_MIN = 40
BRIGHTNESS_MAX = 220

# Tracking
USE_SIMPLE_TRACKING = True
TRACKING_FRAME_WINDOW = 30
MAX_FACES_TO_COLLECT = 200

# Batch Processing
GPU_BATCH_SIZE = 16  # Optimized for CPU

# Temporal Clustering
TEMPORAL_CLUSTER_THRESHOLD = 30

# Storage
LOCAL_STORAGE_DURATION_THRESHOLD = 5
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEXNAME")
VECTOR_DIM = 512

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"⚙️  Configuration:")
print(f"   - Device: {DEVICE}")
print(f"   - Frame Skip: {BASE_FRAME_SKIP}")
print(f"   - Batch Size: {GPU_BATCH_SIZE}")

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
print("\n🔧 Loading FaceNet model...")
model = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)
print(f"✅ FaceNet loaded on {DEVICE}")

print("🔌 Connecting to Pinecone...")
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)
print(f"✅ Connected to index: {PINECONE_INDEX_NAME}")

VIDEO_NAMESPACE = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
print(f"📁 Using namespace: {VIDEO_NAMESPACE}")

# -------------------------------
# CHECK IF NAMESPACE ALREADY EXISTS
# -------------------------------
print("\n🔍 Checking if video already processed...")

try:
    stats = index.describe_index_stats()
    namespace_count = stats.get('namespaces', {}).get(VIDEO_NAMESPACE, {}).get('vector_count', 0)
    
    if namespace_count > 0:
        print(f"\n⚠️  WARNING: Namespace '{VIDEO_NAMESPACE}' already contains {namespace_count} faces!")
        print(f"   This means the video has already been processed and stored.")
        print(f"\n   Options:")
        print(f"   (o) Overwrite - Delete existing data and re-process video")
        print(f"   (s) Skip - Keep existing data, skip to search")
        print(f"   (c) Cancel - Exit program")
        
        response = input("\n   Your choice [o/s/c]: ").lower().strip()
        
        if response == 'c':
            print("   ❌ Cancelled by user")
            sys.exit(0)
        elif response == 'o':
            print(f"\n   🗑️  Clearing {namespace_count} existing faces...")
            index.delete(delete_all=True, namespace=VIDEO_NAMESPACE)
            print(f"   ✅ Namespace cleared - will re-process video")
        elif response == 's':
            print(f"\n   ⏭️  Skipping video processing")
            print(f"   💡 Using existing {namespace_count} stored faces for search")
            # Skip to search section
            use_local_storage = False
            goto_search = True
        else:
            print(f"   ⚠️  Invalid input. Proceeding to overwrite...")
            index.delete(delete_all=True, namespace=VIDEO_NAMESPACE)
            goto_search = False
    else:
        print(f"✅ Namespace is empty - will process video")
        goto_search = False
        
except Exception as e:
    print(f"ℹ️  Could not check namespace (this is normal for first run): {e}")
    goto_search = False

# -------------------------------
# STEP 1: ENCODE REFERENCE IMAGE
# -------------------------------
if not goto_search:
    print("\n📸 Loading reference image...")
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

# -------------------------------
# STEP 2: PROCESS VIDEO
# -------------------------------
if not goto_search:
    print("\n🎬 Processing video...")

    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"📊 Video Info:")
    print(f"   - Duration: {duration:.1f}s | FPS: {fps:.1f} | Total frames: {total_frames}")
    print(f"   - Frame skip: Every {BASE_FRAME_SKIP} frames (~{BASE_FRAME_SKIP/fps:.1f}s)")

    use_local_storage = duration <= LOCAL_STORAGE_DURATION_THRESHOLD
    storage_method = "Local Memory" if use_local_storage else "Pinecone"
    print(f"📦 Storage: {storage_method}")

    # Initialize processing
    frame_count = 0
    frames_processed = 0
    faces_collected = 0
    faces_skipped_quality = 0
    faces_skipped_duplicate = 0

    local_face_storage = []
    batch_vectors = []
    BATCH_SIZE = 100

    tracker = FaceTracker(frame_window=TRACKING_FRAME_WINDOW)
    batch_encoder = BatchFaceEncoder(model, DEVICE, GPU_BATCH_SIZE)
    clusterer = TemporalClusterer(frame_threshold=TEMPORAL_CLUSTER_THRESHOLD)

    start_time = time.time()
    last_progress_time = start_time
    last_progress_percent = 0

    print(f"\n🔄 Extracting faces from video...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Frame skip - only process every Nth frame
        if frame_count % BASE_FRAME_SKIP != 0:
            continue
        
        frames_processed += 1
        
        # Progress update - every 10%
        progress = (frame_count / total_frames) * 100
        progress_milestone = int(progress / 10) * 10
        
        if progress_milestone > last_progress_percent and progress_milestone % 10 == 0:
            elapsed = time.time() - start_time
            fps_processing = frame_count / elapsed if elapsed > 0 else 0
            eta_seconds = (total_frames - frame_count) / fps_processing if fps_processing > 0 else 0
            
            print(f"⏳ {progress_milestone}% | Faces: {faces_collected} | ETA: {eta_seconds:.0f}s")
            last_progress_percent = progress_milestone
        
        # Face detection
        detections = RetinaFace.detect_faces(frame, threshold=0.5)
        if not isinstance(detections, dict):
            continue
        
        for face_id, face_data in detections.items():
            x1, y1, x2, y2 = face_data["facial_area"]
            face_w, face_h = x2 - x1, y2 - y1
            
            # Size filter
            if face_w < MIN_FACE_SIZE or face_h < MIN_FACE_SIZE or \
               face_w > MAX_FACE_SIZE or face_h > MAX_FACE_SIZE:
                continue
            
            # Bounds check
            h, w, _ = frame.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            box = (x1, y1, x2, y2)
            
            # Duplicate check
            if tracker.is_duplicate(frame_count, box):
                faces_skipped_duplicate += 1
                continue
            
            # Extract face
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue
            
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            
            # Quality check
            quality_ok, quality_metrics, confidence = check_face_quality(face_rgb)
            if not quality_ok:
                faces_skipped_quality += 1
                continue
            
            unique_id = str(uuid.uuid4())
            tracker.add_face(frame_count, box, unique_id)
            
            metadata = {
                "id": unique_id,
                "frame": frame_count,
                "quality_confidence": float(confidence)
            }
            batch_encoder.add_face(face_rgb, metadata)
            
            # Process batch
            encoded_faces = batch_encoder.process_batch(force=False)
            
            for emb, meta in encoded_faces:
                faces_collected += 1
                
                if use_local_storage:
                    local_face_storage.append((meta["id"], emb.tolist(), meta))
                else:
                    batch_vectors.append((meta["id"], emb.tolist(), meta))
                
                # Upload to Pinecone in batches
                if len(batch_vectors) >= BATCH_SIZE and not use_local_storage:
                    index.upsert(vectors=batch_vectors, namespace=VIDEO_NAMESPACE)
                    batch_vectors = []
            
            if faces_collected >= MAX_FACES_TO_COLLECT:
                print(f"\n⚠️  Reached max face limit ({MAX_FACES_TO_COLLECT})")
                break
        
        if faces_collected >= MAX_FACES_TO_COLLECT:
            break

    # Flush remaining faces
    print("\n🔄 Processing final batch...")
    encoded_faces = batch_encoder.flush()

    for emb, meta in encoded_faces:
        faces_collected += 1
        if use_local_storage:
            local_face_storage.append((meta["id"], emb.tolist(), meta))
        else:
            batch_vectors.append((meta["id"], emb.tolist(), meta))

    # Upload final batch
    if len(batch_vectors) > 0 and not use_local_storage:
        print(f"📤 Uploading final batch...")
        index.upsert(vectors=batch_vectors, namespace=VIDEO_NAMESPACE)

    cap.release()

    processing_time = time.time() - start_time
    print(f"\n✅ Video processing complete!")
    print(f"   - Total frames: {total_frames}")
    print(f"   - Frames processed: {frames_processed} ({(frames_processed/total_frames)*100:.1f}%)")
    print(f"   - Faces collected: {faces_collected}")
    print(f"   - Faces skipped (quality): {faces_skipped_quality}")
    print(f"   - Faces skipped (duplicates): {faces_skipped_duplicate}")
    print(f"   - Processing time: {processing_time:.1f}s")
    print(f"   - Speed: {frame_count/processing_time:.1f} FPS")
else:
    # Skipped processing, load reference for search
    print("\n📸 Loading reference image for search...")
    ref_img = cv2.imread(IMAGE_PATH)
    if ref_img is None:
        raise FileNotFoundError(f"Could not load reference image: {IMAGE_PATH}")

    ref_img_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    ref_faces = RetinaFace.detect_faces(ref_img_rgb, threshold=0.5)

    if not isinstance(ref_faces, dict) or len(ref_faces) == 0:
        raise ValueError(f"No faces detected in reference image: {IMAGE_PATH}")

    ref_face_data = list(ref_faces.values())[0]
    x1, y1, x2, y2 = ref_face_data["facial_area"]
    ref_face = ref_img_rgb[y1:y2, x1:x2]
    ref_face = cv2.resize(ref_face, (160, 160))

    ref_tensor = torch.tensor(ref_face).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    ref_tensor = ref_tensor.to(DEVICE)

    with torch.no_grad():
        ref_emb = model(ref_tensor).cpu().numpy()[0]
    ref_emb = l2_normalize(ref_emb)
    print(f"✅ Reference face encoded")
    
    use_local_storage = False
    local_face_storage = []
    
    # Get video info for timestamp conversion
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

# -------------------------------
# STEP 3: SEARCH FOR MATCHES
# -------------------------------
print(f"\n🔍 Searching for matches...")

clusterer = TemporalClusterer(frame_threshold=TEMPORAL_CLUSTER_THRESHOLD)
all_matches = []

if use_local_storage:
    for face_id, emb, metadata in local_face_storage:
        distance = cosine_distance(ref_emb, np.array(emb))
        similarity = 1 - distance
        
        if distance < DIST_THRESHOLD:
            confidence = metadata.get('quality_confidence', 0.5)
            clusterer.add_detection(metadata['frame'], distance, confidence)
            all_matches.append({
                'frame': metadata['frame'],
                'distance': distance,
                'similarity': similarity,
                'confidence': confidence,
                'metadata': metadata
            })
else:
    results = index.query(
        vector=ref_emb.tolist(),
        top_k=100,
        include_metadata=True,
        namespace=VIDEO_NAMESPACE
    )
    
    for match in results['matches']:
        distance = 1 - match['score']
        if distance < DIST_THRESHOLD:
            confidence = match['metadata'].get('quality_confidence', 0.5)
            clusterer.add_detection(match['metadata']['frame'], distance, confidence)
            all_matches.append({
                'frame': match['metadata']['frame'],
                'distance': distance,
                'similarity': match['score'],
                'confidence': confidence,
                'metadata': match['metadata']
            })

clusters = clusterer.get_clusters()

print(f"\n📊 Analysis Results:")
print(f"   - Matching frames: {len(all_matches)}")
print(f"   - Appearance segments: {len(clusters)}")

# -------------------------------
# STEP 4: DISPLAY RESULTS
# -------------------------------
print("\n" + "="*70)

if len(clusters) > 0:
    print("✅ RESULT: Person IS PRESENT in the video")
    print(f"\n🎯 Found {len(clusters)} appearance segment(s):\n")
    
    for i, cluster in enumerate(clusters, 1):
        start_time_sec = cluster['start_frame'] / fps
        end_time_sec = cluster['end_frame'] / fps
        duration_sec = end_time_sec - start_time_sec
        
        confidence_pct = cluster['avg_confidence'] * 100
        match_quality = "STRONG" if cluster['best_distance'] < EARLY_EXIT_THRESHOLD else "GOOD"
        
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

print("\n✨ Analysis complete!")