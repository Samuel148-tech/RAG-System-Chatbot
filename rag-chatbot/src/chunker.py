"""
chunker.py — 100-message checkpoint generator (independent of topics)

Every 100 global messages, create a checkpoint with an LLM-generated summary.
Also creates overlapping 20-message raw chunks for fine-grained retrieval.
"""
from dataclasses import dataclass, field
from typing import List
from .parser import Message
from .llm_client import call_llm
import time


@dataclass
class HundredCheckpoint:
    checkpoint_id: str
    start_msg_idx: int
    end_msg_idx: int
    summary: str
    message_count: int = 0


@dataclass
class RawChunk:
    chunk_id: str
    start_msg_idx: int
    end_msg_idx: int
    text: str
    conv_ids: List[int] = field(default_factory=list)


def _format_messages(messages: List[Message]) -> str:
    return "\n".join(f"{m.speaker}: {m.text}" for m in messages)


def _summarize_hundred(messages: List[Message], batch_num: int) -> str:
    """Generate a summary for 100 messages."""
    # Sample 40 messages evenly from the 100 to save tokens
    step = max(1, len(messages) // 40)
    sample = messages[::step][:40]
    text = _format_messages(sample)

    prompt = f"""Summarize the following conversation messages (batch {batch_num}, messages {messages[0].global_idx}–{messages[-1].global_idx}).
Focus on: topics discussed, facts shared about people, activities mentioned, emotions expressed.
Keep it to 3-4 sentences.

Messages:
{text}

Summary:"""
    summary = call_llm(prompt, max_tokens=250)
    return summary if summary else f"Messages {messages[0].global_idx} to {messages[-1].global_idx}: Various conversations."


def create_hundred_checkpoints(messages: List[Message], chunk_size: int = 100) -> List[HundredCheckpoint]:
    """Create one checkpoint per 100 messages."""
    checkpoints = []
    total = len(messages)

    for i in range(0, total, chunk_size):
        batch = messages[i: i + chunk_size]
        if not batch:
            continue

        batch_num = i // chunk_size + 1
        print(f"[Chunker] Creating 100-msg checkpoint {batch_num} (msgs {i}–{i+len(batch)-1})...")
        summary = _summarize_hundred(batch, batch_num)

        cp = HundredCheckpoint(
            checkpoint_id=f"hundred_{batch_num}",
            start_msg_idx=batch[0].global_idx,
            end_msg_idx=batch[-1].global_idx,
            summary=summary,
            message_count=len(batch),
        )
        checkpoints.append(cp)
        time.sleep(0.5)  # Rate limit buffer

    print(f"[Chunker] Created {len(checkpoints)} 100-message checkpoints.")
    return checkpoints


def create_raw_chunks(messages: List[Message], chunk_size: int = 20, overlap: int = 5) -> List[RawChunk]:
    """
    Create overlapping raw message chunks for fine-grained retrieval.
    No LLM calls needed — just text.
    """
    chunks = []
    total = len(messages)
    step = chunk_size - overlap
    chunk_id = 0

    for i in range(0, total, step):
        batch = messages[i: i + chunk_size]
        if not batch:
            continue

        text = _format_messages(batch)
        chunk = RawChunk(
            chunk_id=f"raw_{chunk_id}",
            start_msg_idx=batch[0].global_idx,
            end_msg_idx=batch[-1].global_idx,
            text=text,
            conv_ids=list({m.conv_id for m in batch}),
        )
        chunks.append(chunk)
        chunk_id += 1

    print(f"[Chunker] Created {len(chunks)} raw chunks (size={chunk_size}, overlap={overlap}).")
    return chunks


def checkpoints_to_dict(checkpoints: List[HundredCheckpoint]) -> List[dict]:
    return [
        {
            "checkpoint_id": cp.checkpoint_id,
            "start_msg_idx": cp.start_msg_idx,
            "end_msg_idx": cp.end_msg_idx,
            "summary": cp.summary,
            "message_count": cp.message_count,
        }
        for cp in checkpoints
    ]
