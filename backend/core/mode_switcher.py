def detect_mode(query, user_choice=None):
    """
    Returns mode based on user_choice or query content
    """
    if user_choice:
        return user_choice.upper()

    q = query.lower()
    if "sql" in q or "table" in q:
        return "SQL"
    elif "pdf" in q or "document" in q or "upload" in q:
        return "QnA"
    return "CHAT"