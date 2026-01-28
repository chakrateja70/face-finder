# Hybrid Face Recognition System

A powerful, flexible face recognition and search system for videos using deep learning and vector search. Supports storing, searching, and analyzing faces across multiple videos and people.

## Features
- Store all detected faces from videos into a vector database (Pinecone)
- Search for a person in a video instantly using a reference image
- Batch search: find multiple people in a video or across videos
- Multi-video search: find one person across many videos
- Ultimate search: find multiple people across multiple videos
- Bulk store: store faces from many videos into a single searchable namespace
- Quality filtering, duplicate face tracking, and batch GPU processing

## Modes
- `store`: Store all faces from a single video
- `search`: Search for a person in a stored video
- `batch_search`: Search for multiple people in a video or namespace
- `multi_video_search`: Search for one person across multiple videos
- `ultimate_search`: Search for multiple people across multiple videos
- `bulk_store`: Store faces from multiple videos into one namespace

## Requirements
- Python 3.8+
- See `requirements.txt` for exact package versions
- Pinecone account and API key (for vector database)
- Pretrained models: FaceNet (via facenet-pytorch), RetinaFace

## Quick Start
1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your Pinecone API key and index name in a `.env` file:
   ```env
   PINECONE_API_KEY=your-key-here
   PINECONE_INDEXNAME=your-index-name
   ```
3. Place your videos and reference images in the project folder.
4. Edit `multi_backup.py` to set the desired `MODE` and paths (see config section at the top).
5. Run the script:
   ```bash
   python multi_backup.py
   ```

## Configuration
Edit the top of `multi_backup.py` to set:
- `MODE`: Operation mode (see above)
- `VIDEO_PATH`, `IMAGE_PATH`, `BATCH_IMAGE_PATHS`, `VIDEO_PATHS`: Input files
- Quality and processing parameters as needed

## Output
- Console output with progress, results, and summary tables
- Faces and embeddings are stored in Pinecone for fast search

## Notes
- For best results, use high-quality videos and images
- GPU is recommended for faster processing
- All face detection and recognition is done locally; only embeddings are stored in Pinecone

## License
MIT License

## Author
Your Name Here
