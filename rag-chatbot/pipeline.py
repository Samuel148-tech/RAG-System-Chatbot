import os
import sys
import json
import time

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
# Load .env BEFORE importing src modules so OPENROUTER_API_KEY is set
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_env_path, override=True)

from src.parser import parse_csv, flatten_messages
from src.topic_detector import detect_topics, checkpoints_to_dict as topic_to_dict
from src.chunker import create_hundred_checkpoints, create_raw_chunks, checkpoints_to_dict as hundred_to_dict
from src.indexer import VectorStore
from src.persona_extractor import build_persona

# Config
CSV_PATH = os.getenv("CSV_PATH", "../conversations.csv")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./data/vector_store")
PERSONA_PATH = os.getenv("PERSONA_PATH", "./data/persona.json")
CHECKPOINTS_PATH = os.getenv("CHECKPOINTS_PATH", "./data/checkpoints.json")
MAX_CONVERSATIONS = 1000  # Option A: first 1000 conversations


def main():
    start_time = time.time()
    print("=" * 60)
    print("RAG Pipeline - Processing first 1000 conversations")
    print("=" * 60)

    # Resolve CSV path relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_abs = os.path.join(script_dir, CSV_PATH)
    if not os.path.exists(csv_abs):
        csv_abs = r"c:\shared\conversations.csv"  # Fallback
    print(f"[Pipeline] CSV path: {csv_abs}")

    # Ensure data directory exists
    os.makedirs("./data", exist_ok=True)

    # ── Step 1: Parse CSV ──────────────────────────────────────────
    print("\n[Pipeline] Step 1: Parsing CSV...")
    conversations = parse_csv(csv_abs, max_conversations=MAX_CONVERSATIONS)
    messages = flatten_messages(conversations)
    print(f"[Pipeline] Loaded {len(conversations)} conversations, {len(messages)} messages")

    # ── Step 2: Topic Detection ────────────────────────────────────
    print("\n[Pipeline] Step 2: Topic detection...")
    topic_checkpoints_path = "./data/topic_checkpoints.json"
    
    if os.path.exists(topic_checkpoints_path):
        print("[Pipeline] Loading existing topic checkpoints...")
        with open(topic_checkpoints_path, "r") as f:
            topic_data = json.load(f)
        print(f"[Pipeline] Loaded {len(topic_data)} topic checkpoints from disk.")
        from src.topic_detector import TopicCheckpoint
        topic_checkpoints = [
            TopicCheckpoint(**{k: v for k, v in cp.items() if k != 'message_count'}, 
                           message_count=cp.get('message_count', 0))
            for cp in topic_data
        ]
    else:
        topic_checkpoints = detect_topics(messages, window_size=20, check_every=15)
        topic_data = topic_to_dict(topic_checkpoints)
        with open(topic_checkpoints_path, "w") as f:
            json.dump(topic_data, f, indent=2)
        print(f"[Pipeline] Saved {len(topic_data)} topic checkpoints.")

    # ── Step 3: 100-message checkpoints ───────────────────────────
    print("\n[Pipeline] Step 3: Creating 100-message checkpoints...")
    hundred_checkpoints_path = "./data/hundred_checkpoints.json"
    
    if os.path.exists(hundred_checkpoints_path):
        print("[Pipeline] Loading existing 100-msg checkpoints...")
        with open(hundred_checkpoints_path, "r") as f:
            hundred_data = json.load(f)
        print(f"[Pipeline] Loaded {len(hundred_data)} 100-msg checkpoints.")
        from src.chunker import HundredCheckpoint
        hundred_checkpoints = [HundredCheckpoint(**cp) for cp in hundred_data]
    else:
        hundred_checkpoints = create_hundred_checkpoints(messages)
        hundred_data = hundred_to_dict(hundred_checkpoints)
        with open(hundred_checkpoints_path, "w") as f:
            json.dump(hundred_data, f, indent=2)
        print(f"[Pipeline] Saved {len(hundred_data)} 100-msg checkpoints.")

    # ── Step 4: Raw chunks ─────────────────────────────────────────
    print("\n[Pipeline] Step 4: Creating raw chunks...")
    raw_chunks = create_raw_chunks(messages, chunk_size=20, overlap=5)

    # ── Step 5: Index in ChromaDB ─────────────────────────────────
    print("\n[Pipeline] Step 5: Indexing in ChromaDB...")
    store = VectorStore(persist_dir=VECTOR_STORE_PATH)
    store.index_topic_checkpoints(topic_checkpoints)
    store.index_hundred_checkpoints(hundred_checkpoints)
    store.index_raw_chunks(raw_chunks)
    
    stats = store.get_stats()
    print(f"[Pipeline] ChromaDB stats: {stats}")

    # Save combined checkpoint summary
    checkpoints_summary = {
        "topic_checkpoints": len(topic_checkpoints),
        "hundred_checkpoints": len(hundred_checkpoints),
        "raw_chunks": len(raw_chunks),
        "total_messages": len(messages),
        "total_conversations": len(conversations),
    }
    with open(CHECKPOINTS_PATH, "w") as f:
        json.dump(checkpoints_summary, f, indent=2)

    # ── Step 6: Persona Extraction ─────────────────────────────────
    print("\n[Pipeline] Step 6: Extracting user persona...")
    
    if os.path.exists(PERSONA_PATH):
        print("[Pipeline] Persona already exists, skipping extraction.")
    else:
        persona = build_persona(conversations, batch_size=30)
        with open(PERSONA_PATH, "w") as f:
            json.dump(persona, f, indent=2)
        print(f"[Pipeline] Persona saved to {PERSONA_PATH}")

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"[Pipeline] DONE in {elapsed/60:.1f} minutes")
    print(f"[Pipeline] Topic checkpoints: {len(topic_checkpoints)}")
    print(f"[Pipeline] 100-msg checkpoints: {len(hundred_checkpoints)}")
    print(f"[Pipeline] Raw chunks: {len(raw_chunks)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
