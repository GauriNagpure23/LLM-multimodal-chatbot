# backend/llm/chat_utils.py

MAX_HISTORY_MESSAGES = 10  # only send last 10 messages
MAX_TOKENS_RESPONSE = 500  # limit output tokens

def truncate_chat_history(chat_history):
    """
    Keep only the last N messages to avoid exceeding API token limits.
    """
    if len(chat_history) > MAX_HISTORY_MESSAGES:
        return chat_history[-MAX_HISTORY_MESSAGES:]
    return chat_history