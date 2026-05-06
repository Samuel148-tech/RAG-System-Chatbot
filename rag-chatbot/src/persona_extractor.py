"""
persona_extractor.py — Extract user persona from conversations

Processes conversations in batches and aggregates into a structured persona JSON:
- habits
- personal_facts
- personality_traits
- communication_style
"""
import json
import re
from typing import List
from .parser import Conversation
from .llm_client import call_llm_json, call_llm
import time


EXTRACTION_PROMPT = """Analyze these conversations and extract information about the users (primarily User 1 and User 2).
Return a JSON object with these exact keys:

{{
  "habits": ["list of behavioral habits mentioned (e.g., 'wakes up early', 'reads before bed', 'exercises regularly')"],
  "personal_facts": ["list of concrete facts (e.g., 'has a dog named Buddy', 'works as a nurse', 'lives in Portland')"],
  "personality_traits": ["list of personality traits (e.g., 'friendly', 'curious', 'humorous', 'empathetic')"],
  "communication_patterns": ["list of communication style observations (e.g., 'uses casual greetings', 'shares personal stories', 'asks follow-up questions')"],
  "interests": ["list of interests/hobbies mentioned"],
  "emotions": ["list of emotional themes (e.g., 'expresses excitement about new experiences', 'shows concern for others')"]
}}

Conversations:
{conversations}

Return ONLY the JSON object, no explanation."""


def _format_conversations(convs: List[Conversation], max_chars: int = 4000) -> str:
    """Format conversations for LLM input, truncating to max_chars."""
    parts = []
    total = 0
    for conv in convs:
        text = conv.text
        if total + len(text) > max_chars:
            remaining = max_chars - total
            if remaining > 100:
                parts.append(text[:remaining])
            break
        parts.append(text)
        total += len(text)
        parts.append("---")
    return "\n".join(parts)


def extract_batch(convs: List[Conversation]) -> dict:
    """Extract persona signals from a batch of conversations."""
    formatted = _format_conversations(convs)
    prompt = EXTRACTION_PROMPT.format(conversations=formatted)
    
    result = call_llm_json(prompt, max_tokens=600)
    if not result:
        return {}
    return result


def _merge_persona(batches: List[dict]) -> dict:
    """Merge and deduplicate persona extractions from multiple batches."""
    merged = {
        "habits": [],
        "personal_facts": [],
        "personality_traits": [],
        "communication_patterns": [],
        "interests": [],
        "emotions": [],
    }

    # Collect all items
    all_items = {key: [] for key in merged}
    for batch in batches:
        for key in merged:
            items = batch.get(key, [])
            if isinstance(items, list):
                all_items[key].extend(items)

    # Deduplicate by semantic similarity (simple: lowercase + strip)
    for key in merged:
        seen = set()
        deduped = []
        for item in all_items[key]:
            if not isinstance(item, str):
                continue
            normalized = re.sub(r'\s+', ' ', item.lower().strip())
            if normalized not in seen and len(normalized) > 3:
                seen.add(normalized)
                deduped.append(item.strip())
        merged[key] = deduped[:30]  # Keep top 30 per category

    return merged


def _generate_persona_summary(persona: dict) -> str:
    """Generate a narrative summary of the persona."""
    prompt = f"""Based on this persona data extracted from conversations, write a 3-4 sentence narrative description of who this user is.
Be specific and grounded in the data.

Persona data:
{json.dumps(persona, indent=2)}

Write a natural, specific description:"""
    
    summary = call_llm(prompt, max_tokens=300)
    return summary if summary else "A conversational user who engages in a variety of topics."


def _analyze_communication_style(conversations: List[Conversation]) -> dict:
    """Analyze communication style metrics from raw conversation data."""
    total_msgs = 0
    total_chars = 0
    emoji_count = 0
    question_count = 0
    exclamation_count = 0
    greeting_patterns = set()
    
    emoji_pattern = re.compile(
        "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0\U000024C2-\U0001F251]+",
        flags=re.UNICODE,
    )
    greeting_words = ["hi", "hello", "hey", "howdy", "greetings", "good morning", "good evening"]

    for conv in conversations:
        for msg in conv.messages:
            text = msg.text
            total_msgs += 1
            total_chars += len(text)
            if emoji_pattern.search(text):
                emoji_count += 1
            if "?" in text:
                question_count += 1
            if "!" in text:
                exclamation_count += 1
            
            lower = text.lower()
            for g in greeting_words:
                if lower.startswith(g):
                    greeting_patterns.add(g.capitalize() + "!")
                    break

    avg_len = total_chars / total_msgs if total_msgs > 0 else 0
    
    if avg_len < 50:
        length_desc = "very short (< 50 chars)"
    elif avg_len < 150:
        length_desc = "short to medium (50-150 chars)"
    elif avg_len < 300:
        length_desc = "medium (150-300 chars)"
    else:
        length_desc = "long (300+ chars)"

    emoji_rate = emoji_count / total_msgs if total_msgs > 0 else 0
    question_rate = question_count / total_msgs if total_msgs > 0 else 0
    exclamation_rate = exclamation_count / total_msgs if total_msgs > 0 else 0

    return {
        "avg_message_length": length_desc,
        "avg_chars_per_message": round(avg_len, 1),
        "emoji_usage": "high" if emoji_rate > 0.3 else "medium" if emoji_rate > 0.1 else "low",
        "question_asking_rate": "high" if question_rate > 0.4 else "medium" if question_rate > 0.2 else "low",
        "exclamation_rate": "high" if exclamation_rate > 0.4 else "medium" if exclamation_rate > 0.15 else "low",
        "tone": "casual" if avg_len < 150 else "moderate",
        "common_greetings": list(greeting_patterns)[:5],
        "total_messages_analyzed": total_msgs,
    }


def build_persona(
    conversations: List[Conversation],
    batch_size: int = 30,
) -> dict:
    """
    Build a full user persona from conversations.
    
    Args:
        conversations: List of Conversation objects
        batch_size: Number of conversations per LLM batch
    
    Returns:
        Structured persona dict
    """
    print(f"[Persona] Building persona from {len(conversations)} conversations...")
    
    # Analyze communication style (no LLM needed)
    comm_style = _analyze_communication_style(conversations)
    print(f"[Persona] Communication style analyzed.")

    # LLM-based extraction in batches
    batch_results = []
    for i in range(0, len(conversations), batch_size):
        batch = conversations[i: i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (len(conversations) + batch_size - 1) // batch_size
        print(f"[Persona] Extracting batch {batch_num}/{total_batches}...")
        
        result = extract_batch(batch)
        if result:
            batch_results.append(result)
        time.sleep(0.5)

    # Merge all batches
    merged = _merge_persona(batch_results)
    
    # Generate narrative summary
    print("[Persona] Generating narrative summary...")
    narrative = _generate_persona_summary(merged)

    persona = {
        "summary": narrative,
        "habits": merged.get("habits", []),
        "personal_facts": merged.get("personal_facts", []),
        "personality_traits": merged.get("personality_traits", []),
        "interests": merged.get("interests", []),
        "emotions": merged.get("emotions", []),
        "communication_style": {
            **comm_style,
            "patterns": merged.get("communication_patterns", []),
        },
        "metadata": {
            "conversations_analyzed": len(conversations),
            "batches_processed": len(batch_results),
        },
    }

    print(f"[Persona] Done. Extracted {len(merged['habits'])} habits, "
          f"{len(merged['personal_facts'])} facts, "
          f"{len(merged['personality_traits'])} traits.")
    return persona
