<img width="1907" height="855" alt="Screenshot 2026-05-06 163013" src="https://github.com/user-attachments/assets/af41a473-a0a3-402f-b909-61327f1fd230" />
<img width="1917" height="864" alt="Screenshot 2026-05-06 162920" src="https://github.com/user-attachments/assets/9925bc10-0d7e-42f0-8271-de129443f5b4" />
<img width="1918" height="867" alt="Screenshot 2026-05-06 163032" src="https://github.com/user-attachments/assets/1a972f47-84ba-4f4e-8240-d884418e167c" />
# RAG Conversation Analyst

A full-stack RAG (Retrieval-Augmented Generation) chatbot that processes 1,000 real conversations (~17,000 messages), builds topic checkpoints, extracts a user persona, and answers questions via a premium chat UI.

---

## How Topic Change Detection Works

Messages are processed **chronologically** in sliding windows of 20 messages. Every 15 messages, an LLM call is made:

```
"Given these recent messages, has the topic significantly changed
compared to the previous topic '{prev_topic}'?
Return JSON: {changed: bool, new_topic: str}"
```

When a change is detected:
1. The current segment is **closed** as a `TopicCheckpoint`
2. An LLM summary is generated for that segment (2–3 sentences)
3. A new segment begins with the new topic

**Output example:**
```
Topic 1 → msgs 0–89   → "Users discussed introductions, hometowns, and moving to new cities..."
Topic 2 → msgs 90–174 → "Conversation shifted to hobbies — cooking, reading, and outdoor activities..."
Topic 3 → msgs 175–... → "Jobs and careers were the focus, with users sharing their professions..."
```

100-message checkpoints are created **independently** — every 100 global messages gets an LLM summary regardless of topic boundaries.

---

## How Retrieval Works

On each user query, three parallel searches run:

| Source | Collection | Results |
|--------|-----------|---------|
| Topic summaries | `topic_checkpoints` | Top 3 by cosine similarity |
| 100-msg summaries | `hundred_checkpoints` | Top 2 |
| Raw message chunks | `raw_chunks` (20-msg, 5-overlap) | Top 4 |

All results are combined into a context block and sent to the LLM with a system prompt. For persona-related queries, the `persona.json` is also injected.

**Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local, free)  
**Vector DB:** ChromaDB (persistent)  
**LLM:** OpenRouter → `meta-llama/llama-3.3-8b-instruct:free`

---

## How the Persona is Built

Conversations are processed in **batches of 30**. Each batch sends an LLM prompt:

```
"From these conversations extract: habits, personal_facts,
personality_traits, communication_patterns, interests, emotions"
```

All batch results are merged and deduplicated. Communication style metrics (avg message length, emoji usage, question rate, exclamation rate) are computed **statistically** from raw text — no LLM needed.

Finally, a narrative summary is generated from the merged data.

**Persona structure:**
```json
{
  "summary": "A friendly, curious individual who...",
  "habits": ["exercises regularly", "reads before bed", ...],
  "personal_facts": ["has pets", "works in tech or healthcare", ...],
  "personality_traits": ["warm", "curious", "empathetic", ...],
  "interests": ["cooking", "hiking", "reading", ...],
  "communication_style": {
    "avg_message_length": "short to medium",
    "emoji_usage": "low",
    "tone": "casual"
  }
}
```

---

## Setup & Running Locally

### 1. Install dependencies
```bash
cd c:\shared\rag-chatbot
pip install -r requirements.txt
```

### 2. Configure environment
The `.env` file is already configured with your OpenRouter key.

### 3. Run the processing pipeline (once)
```bash
python pipeline.py
```
This processes the first 1,000 conversations and saves:
- `data/topic_checkpoints.json`
- `data/hundred_checkpoints.json`
- `data/persona.json`
- `data/chroma_db/` (vector embeddings)

### 4. Start the API server
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open the chat UI
Navigate to: http://localhost:8000

---

## API Endpoints

| Method | Endpoint | Description |
|--------|---------|-------------|
| GET | `/` | Chat UI |
| POST | `/chat` | RAG query |
| GET | `/persona` | Full persona JSON |
| GET | `/stats` | Pipeline statistics |
| GET | `/topics` | All topic checkpoints |
| GET | `/hundreds` | All 100-msg checkpoints |
| GET | `/health` | Health check |

---

## Deployment (Railway)

```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy

railway login
railway up
``` 
Set environment variable `OPENROUTER_API_KEY` in Railway dashboard.
Upload the `data/` folder contents (pre-processed) as part of the image or use Railway volumes.
## Loom link 
https://www.loom.com/share/e2316bff24624b779a979dc257ef9495
