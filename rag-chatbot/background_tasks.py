import os
import sys
import json
import time

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(".env", override=True)

from src.parser import parse_csv, flatten_messages
from src.chunker import create_hundred_checkpoints, create_raw_chunks, checkpoints_to_dict as hundred_to_dict
from src.persona_extractor import build_persona
from src.indexer import VectorStore

def main():
    print("[BackgroundTasks] Starting Step 3 (100-msg), Step 4 (Raw), Step 5 (Partial Indexing), and Step 6 (Persona)...")
    
    csv_abs = r"c:\shared\conversations.csv"
    conversations = parse_csv(csv_abs, max_conversations=1000)
    messages = flatten_messages(conversations)
    
    # Ensure data dir
    os.makedirs("./data", exist_ok=True)
    
    # Step 3: 100-msg checkpoints
    print("[BackgroundTasks] Creating 100-msg checkpoints...")
    hundred_checkpoints_path = "./data/hundred_checkpoints.json"
    if os.path.exists(hundred_checkpoints_path):
        print("[BackgroundTasks] Loading existing 100-msg checkpoints...")
        with open(hundred_checkpoints_path, "r") as f:
            hundred_data = json.load(f)
        from src.chunker import HundredCheckpoint
        hundred_checkpoints = [HundredCheckpoint(**cp) for cp in hundred_data]
    else:
        hundred_checkpoints = create_hundred_checkpoints(messages)
        hundred_data = hundred_to_dict(hundred_checkpoints)
        with open(hundred_checkpoints_path, "w") as f:
            json.dump(hundred_data, f, indent=2)
        print(f"[BackgroundTasks] Saved {len(hundred_data)} 100-msg checkpoints.")
    
    # Step 4: Raw chunks
    print("[BackgroundTasks] Creating raw chunks...")
    raw_chunks = create_raw_chunks(messages, chunk_size=20, overlap=5)
    
    # Step 5: Indexing (Raw and Hundred)
    print("[BackgroundTasks] Indexing raw and hundred checkpoints...")
    store = VectorStore(persist_dir=os.getenv("VECTOR_STORE_PATH", "./data/vector_store"))
    store.index_hundred_checkpoints(hundred_checkpoints)
    store.index_raw_chunks(raw_chunks)
    print("[BackgroundTasks] Partial indexing complete.")
    
    # Step 6: Persona Extraction
    print("[BackgroundTasks] Extracting user persona...")
    if os.path.exists("./data/persona.json"):
        print("[BackgroundTasks] Persona already exists, skipping.")
    else:
        persona = build_persona(conversations, batch_size=30)
        with open("./data/persona.json", "w") as f:
            json.dump(persona, f, indent=2)
        print("[BackgroundTasks] Persona saved.")

    print("[BackgroundTasks] DONE. Step 2 (Topics) is still running in the other process.")

if __name__ == "__main__":
    main()
