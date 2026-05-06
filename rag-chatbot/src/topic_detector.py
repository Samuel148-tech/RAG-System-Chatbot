"""
topic_detector.py — LLM-based topic change detection

Algorithm:
- Process messages in chronological order in sliding windows of 20 messages
- Every window, check if topic has changed from the previous detected topic
- On change: close current topic chunk, generate summary, open new chunk
- Output: list of TopicCheckpoint objects
"""
import json
import time
from dataclasses import dataclass, field
from typing import List, Optional
from .parser import Message
from .llm_client import call_llm_json, call_llm


@dataclass
class TopicCheckpoint:
    checkpoint_id: str
    topic: str
    start_msg_idx: int
    end_msg_idx: int
    summary: str
    conv_ids: List[int] = field(default_factory=list)
    message_count: int = 0


def _format_window(messages: List[Message]) -> str:
    """Format a list of messages for LLM input."""
    lines = []
    for m in messages:
        lines.append(f"{m.speaker}: {m.text}")
    return "\n".join(lines)


def _detect_topic_change(
    window_messages: List[Message],
    current_topic: str,
    current_topic_sample: str,
) -> dict:
    """
    Ask LLM if the topic has changed in the new window.
    Returns: {changed: bool, new_topic: str}
    """
    window_text = _format_window(window_messages)
    prompt = f"""You are analyzing conversation snippets to detect topic changes.

Previous topic: "{current_topic}"
Previous conversation sample:
{current_topic_sample[:300]}

New conversation window:
{window_text}

Has the topic significantly changed? A topic change means the conversation has shifted to a clearly different subject (e.g., from cooking to sports, from jobs to travel).

Respond with ONLY valid JSON:
{{"changed": true/false, "new_topic": "brief topic name (3-5 words)"}}"""

    result = call_llm_json(prompt, max_tokens=100)
    if result and "changed" in result:
        return result
    return {"changed": False, "new_topic": current_topic}


def _generate_topic_summary(messages: List[Message], topic: str) -> str:
    """Generate a 2-3 sentence summary of a topic segment."""
    text = _format_window(messages[:50])  # First 50 messages max to save tokens
    prompt = f"""Summarize the following conversation segment about "{topic}" in 2-3 concise sentences.
Focus on the key information shared, topics discussed, and any notable facts.

Conversation:
{text}

Summary (2-3 sentences):"""

    summary = call_llm(prompt, max_tokens=200)
    return summary if summary else f"Conversation segment covering the topic: {topic}"


def _infer_initial_topic(messages: List[Message]) -> str:
    """Infer the topic of the first window of messages."""
    window_text = _format_window(messages[:20])
    prompt = f"""What is the main topic of this conversation? Reply with a brief topic name (3-5 words only).

Conversation:
{window_text}

Topic:"""
    result = call_llm(prompt, max_tokens=20)
    return result.strip('"').strip() if result else "General Conversation"


def detect_topics(
    messages: List[Message],
    window_size: int = 20,
    check_every: int = 15,
    progress_path: str = None,
) -> List[TopicCheckpoint]:
    """
    Process messages chronologically and detect topic changes.
    Phase 1: fast boundary detection (no summary LLM calls)
    Phase 2: generate summaries for each segment in bulk
    """
    import json as _json
    import sys

    if not messages:
        return []

    print(f"[TopicDetector] Processing {len(messages)} messages...", flush=True)

    # ── Phase 1: Detect boundaries (fast, 1 LLM call per window) ──
    boundaries = []   # list of (start_idx, end_idx, topic_name, msgs)
    topic_id = 0

    initial_topic = _infer_initial_topic(messages[:window_size])
    print(f"[TopicDetector] Initial topic: '{initial_topic}'", flush=True)

    current_topic = initial_topic
    current_topic_msgs: List[Message] = []
    current_topic_sample = _format_window(messages[:window_size])

    i = 0
    total = len(messages)

    while i < total:
        batch_end = min(i + check_every, total)
        batch = messages[i:batch_end]
        current_topic_msgs.extend(batch)

        lookback_start = max(0, i - window_size // 2)
        window = messages[lookback_start:batch_end]

        changed = False
        new_topic = current_topic

        if i > 0:
            result = _detect_topic_change(window, current_topic, current_topic_sample)
            changed = result.get("changed", False)
            new_topic = result.get("new_topic", current_topic)

        if changed and new_topic and new_topic != current_topic:
            end_idx = messages[i - 1].global_idx if i > 0 else 0
            print(f"[TopicDetector] Topic change: '{current_topic}' -> '{new_topic}' at msg {i}", flush=True)
            boundaries.append((current_topic, list(current_topic_msgs), topic_id))
            topic_id += 1
            current_topic = new_topic
            current_topic_msgs = list(batch)
            current_topic_sample = _format_window(batch)
        else:
            current_topic_sample = _format_window(current_topic_msgs[-window_size:])

        i = batch_end
        if i % 300 == 0:
            print(f"[TopicDetector] Progress: {i}/{total} msgs, {len(boundaries)} boundaries", flush=True)
        time.sleep(0.1)  # minimal sleep

    # Final segment
    if current_topic_msgs:
        boundaries.append((current_topic, list(current_topic_msgs), topic_id))

    print(f"[TopicDetector] Phase 1 done. {len(boundaries)} topic segments found.", flush=True)

    # ── Phase 2: Generate summaries ────────────────────────────────
    checkpoints = []
    for idx, (topic, msgs, tid) in enumerate(boundaries):
        print(f"[TopicDetector] Summarizing topic {idx+1}/{len(boundaries)}: '{topic}'", flush=True)
        summary = _generate_topic_summary(msgs, topic)
        cp = TopicCheckpoint(
            checkpoint_id=f"topic_{tid}",
            topic=topic,
            start_msg_idx=msgs[0].global_idx,
            end_msg_idx=msgs[-1].global_idx,
            summary=summary,
            conv_ids=list({m.conv_id for m in msgs}),
            message_count=len(msgs),
        )
        checkpoints.append(cp)
        time.sleep(0.1)

    print(f"[TopicDetector] Done. Created {len(checkpoints)} topic checkpoints.", flush=True)
    return checkpoints


def checkpoints_to_dict(checkpoints: List[TopicCheckpoint]) -> List[dict]:
    """Serialize checkpoints to dicts for JSON storage."""
    return [
        {
            "checkpoint_id": cp.checkpoint_id,
            "topic": cp.topic,
            "start_msg_idx": cp.start_msg_idx,
            "end_msg_idx": cp.end_msg_idx,
            "summary": cp.summary,
            "conv_ids": cp.conv_ids,
            "message_count": cp.message_count,
        }
        for cp in checkpoints
    ]
