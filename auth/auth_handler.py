import uuid
from database.db_manager import get_connection
from auth.password_utils import hash_password, verify_password, validate_password
from auth.jwt_handler import create_token

def register_user(username, email, password):
    valid, msg = validate_password(password)
    if not valid:
        return {"error": msg}
    if not username or len(username.strip()) < 3:
        return {"error": "Username must be at least 3 characters."}

    conn = get_connection("users")
    try:
        user_id = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO users (user_id, username, email, password_hash) VALUES (?,?,?,?)",
            (user_id, username.strip(), email.strip() if email else None, hash_password(password))
        )
        conn.commit()
        return {"message": "Registered successfully!"}
    except Exception as e:
        if "UNIQUE" in str(e):
            return {"error": "Username or email already exists."}
        return {"error": str(e)}
    finally:
        conn.close()

def login_user(username, password):
    conn = get_connection("users")
    row = conn.execute(
        "SELECT user_id, password_hash FROM users WHERE username=?", (username,)
    ).fetchone()
    conn.close()
    if not row:
        return {"error": "User not found."}
    if not verify_password(password, row["password_hash"]):
        return {"error": "Incorrect password."}
    return {
        "message": "Login successful",
        "token": create_token(row["user_id"]),
        "user_id": row["user_id"]
    }