"""
parser.py — CSV conversation parser
Reads conversations.csv and assigns global message indices.
Each row = one conversation. Messages separated by newlines, prefixed User 1: / User 2:
"""
import csv
import io
import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Message:
    global_idx: int
    conv_id: int
    speaker: str
    text: str


@dataclass
class Conversation:
    conv_id: int
    messages: List[Message] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(f"{m.speaker}: {m.text}" for m in self.messages)


def parse_csv(csv_path: str, max_conversations: Optional[int] = None) -> List[Conversation]:
    """Parse the conversations CSV file into structured Conversation objects."""
    conversations = []
    global_msg_idx = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        content = f.read()

    reader = csv.reader(io.StringIO(content))

    for conv_id, row in enumerate(reader):
        if not row or not row[0].strip():
            continue
        if max_conversations and conv_id >= max_conversations:
            break

        raw_text = row[0].strip()
        lines = raw_text.split("\n")

        conv = Conversation(conv_id=conv_id)
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Parse "User 1: text" or "User 2: text"
            match = re.match(r"^(User\s+\d+)\s*:\s*(.+)$", line, re.IGNORECASE)
            if match:
                speaker = match.group(1).strip()
                text = match.group(2).strip()
                msg = Message(
                    global_idx=global_msg_idx,
                    conv_id=conv_id,
                    speaker=speaker,
                    text=text,
                )
                conv.messages.append(msg)
                global_msg_idx += 1
            else:
                # Continuation of previous message
                if conv.messages:
                    conv.messages[-1].text += " " + line

        if conv.messages:
            conversations.append(conv)

    print(f"[Parser] Parsed {len(conversations)} conversations, {global_msg_idx} total messages")
    return conversations


def flatten_messages(conversations: List[Conversation]) -> List[Message]:
    """Flatten all conversations into a single ordered list of messages."""
    msgs = []
    for conv in conversations:
        msgs.extend(conv.messages)
    return msgs
