"""
rag_engine.py — RAG query engine

On each user query:
1. Embed query → search topic_checkpoints (top 3)
2. Embed query → search raw_chunks (top 5)
3. Combine context
4. Generate answer via OpenRouter LLM
"""
import json
from typing import Optional
from .indexer import VectorStore
from .llm_client import call_llm

SYSTEM_PROMPT = """You are an intelligent assistant that answers questions about a dataset of real conversations between people.
You have access to:
1. Topic summaries: high-level summaries of conversation topics
2. Raw conversation excerpts: actual messages from conversations
3. A user persona: extracted habits, personality traits, and facts about users

When answering:
- Be specific and cite evidence from the conversations
- If asked about habits or personality, use the persona data
- If asked about specific topics or facts, use the retrieved conversation context
- Be conversational and insightful
- If you don't have enough information, say so clearly"""


def build_context(
    query: str,
    store: VectorStore,
    persona: Optional[dict],
    n_topics: int = 3,
    n_raw: int = 4,
) -> str:
    """Build the RAG context string for a query."""
    parts = []

    # 1. Topic checkpoint retrieval
    topic_results = store.query_topics(query, n_results=n_topics)
    if topic_results:
        parts.append("## Relevant Topic Summaries")
        for r in topic_results:
            meta = r.get("metadata", {})
            topic = meta.get("topic", "Unknown")
            msg_range = f"msgs {meta.get('start_msg_idx', '?')}–{meta.get('end_msg_idx', '?')}"
            parts.append(f"**Topic: {topic}** ({msg_range})\n{r['text']}")
        parts.append("")

    # 2. Raw chunk retrieval
    raw_results = store.query_raw(query, n_results=n_raw)
    if raw_results:
        parts.append("## Relevant Conversation Excerpts")
        for r in raw_results:
            meta = r.get("metadata", {})
            msg_range = f"msgs {meta.get('start_msg_idx', '?')}–{meta.get('end_msg_idx', '?')}"
            parts.append(f"**Excerpt** ({msg_range}):\n{r['text'][:600]}")
            parts.append("")

    # 3. Persona context (always included for persona-related queries)
    persona_keywords = ["person", "habit", "personality", "talk", "communicate", "who", "like", "enjoy", "feel"]
    is_persona_query = any(kw in query.lower() for kw in persona_keywords)
    
    if persona and is_persona_query:
        parts.append("## User Persona")
        parts.append(f"**Summary:** {persona.get('summary', '')}")
        
        if persona.get("habits"):
            parts.append(f"**Habits:** {', '.join(persona['habits'][:8])}")
        if persona.get("personality_traits"):
            parts.append(f"**Personality:** {', '.join(persona['personality_traits'][:8])}")
        if persona.get("interests"):
            parts.append(f"**Interests:** {', '.join(persona['interests'][:8])}")
        
        comm = persona.get("communication_style", {})
        if comm:
            parts.append(f"**Communication:** Avg message length: {comm.get('avg_message_length', 'N/A')}, "
                        f"Emoji usage: {comm.get('emoji_usage', 'N/A')}, "
                        f"Tone: {comm.get('tone', 'N/A')}")

    return "\n".join(parts)


def answer_query(
    query: str,
    store: VectorStore,
    persona: Optional[dict],
    chat_history: list = None,
) -> str:
    """
    Answer a user query using RAG.
    
    Args:
        query: The user's question
        store: ChromaDB vector store
        persona: Extracted persona dict
        chat_history: Previous [{"role": "user/assistant", "content": "..."}]
    
    Returns:
        Answer string
    """
    context = build_context(query, store, persona)
    
    if not context.strip():
        # Fallback: answer from persona only
        if persona:
            prompt = f"""Based on the user persona data below, answer this question: {query}

Persona:
{json.dumps(persona, indent=2)}

Answer:"""
            return call_llm(prompt, system=SYSTEM_PROMPT, max_tokens=400)
        return "I don't have enough context to answer that question. The data pipeline may still be processing."

    # Build prompt with history
    history_text = ""
    if chat_history:
        for turn in chat_history[-4:]:  # Last 4 turns
            role = turn.get("role", "user")
            content = turn.get("content", "")
            history_text += f"\n{role.capitalize()}: {content}"

    prompt = f"""Using the context below, answer the following question thoughtfully and specifically.

{context}

{f'Previous conversation:{history_text}' if history_text else ''}

Question: {query}

Answer:"""

    response = call_llm(prompt, system=SYSTEM_PROMPT, max_tokens=600, temperature=0.4)
    return response if response else "I encountered an error generating the response. Please try again."
