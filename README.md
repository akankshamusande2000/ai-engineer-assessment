# AI / ML Engineer Practical Assessment

| Exercise | Folder | Run |
|---|---|---|
| 1. Mall video object counting | [`exercise1/`](exercise1/) | `cd exercise1` then `python practical.py <video.mp4>` |
| 2. Fast support agent with tiered cache | [`exercise2/`](exercise2/) | `cd exercise2`, `python seed.py`, then `uvicorn app.main:app` |

Each folder has its own README with setup, design choices, sample output and limitations.

## Pretrained models, services and tools used

- **Exercise 1:** Ultralytics YOLO11n (COCO-pretrained), ByteTrack, OpenCV
- **Exercise 2:** Groq API (`openai/gpt-oss-120b`) for tool calling, Chroma vector store, `all-MiniLM-L6-v2` embeddings (Chroma's built-in ONNX version), FastAPI, SQLite
- **AI coding assistant:** Claude Code, used for debugging, code and README writing
