"""
RumorRadar - Database Initialization
"""
import sqlite3
from datetime import datetime


DATABASE = "rumor_radar.db"


def init_db():
    """Initialize database with all tables"""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    # Create sessions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            metadata TEXT
        )
    """)
    
    # Create tasks table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            result TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions (id)
        )
    """)
    
    # Create messages table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (task_id) REFERENCES tasks (id)
        )
    """)
    
    # Create rumor_candidates table - 可疑说法候选表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS rumor_candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim TEXT NOT NULL,
            source TEXT NOT NULL,
            suspicious_score INTEGER NOT NULL DEFAULT 0,
            reason TEXT,
            fetch_time TEXT NOT NULL,
            checked BOOLEAN NOT NULL DEFAULT 0,
            check_result TEXT,
            check_time TEXT
        )
    """)
    
    # Create rumor_checks table - 谣言核查记录表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS rumor_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim TEXT NOT NULL,
            result TEXT NOT NULL,
            evidence TEXT,
            created_at TEXT NOT NULL
        )
    """)
    
    conn.commit()
    conn.close()
    print(f"Database '{DATABASE}' initialized successfully.")


def get_db():
    """Get database connection with row factory"""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def create_session(session_id: str, metadata: dict = None):
    """Create a new session"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    import json
    cursor.execute(
        "INSERT INTO sessions (id, created_at, updated_at, metadata) VALUES (?, ?, ?, ?)",
        (session_id, now, now, json.dumps(metadata) if metadata else None)
    )
    conn.commit()
    conn.close()
    return session_id


def create_task(task_id: str, session_id: str):
    """Create a new task"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    cursor.execute(
        "INSERT INTO tasks (id, session_id, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (task_id, session_id, "pending", now, now)
    )
    conn.commit()
    conn.close()
    return task_id


def create_message(message_id: str, task_id: str, role: str, content: str):
    """Create a new message"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    cursor.execute(
        "INSERT INTO messages (id, task_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
        (message_id, task_id, role, content, now)
    )
    conn.commit()
    conn.close()
    return message_id


# ========== Rumor Candidate Functions ==========

def add_rumor_candidate(claim: str, source: str, suspicious_score: int, reason: str):
    """Add a new rumor candidate to database"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    # Check for duplicates
    cursor.execute("SELECT id FROM rumor_candidates WHERE claim = ?", (claim,))
    if cursor.fetchone():
        conn.close()
        return None  # Already exists
    
    cursor.execute(
        "INSERT INTO rumor_candidates (claim, source, suspicious_score, reason, fetch_time) VALUES (?, ?, ?, ?, ?)",
        (claim, source, suspicious_score, reason, now)
    )
    conn.commit()
    candidate_id = cursor.lastrowid
    conn.close()
    return candidate_id


def get_daily_rumor_candidates(date_str: str = None):
    """Get rumor candidates for today"""
    conn = get_db()
    cursor = conn.cursor()
    
    if not date_str:
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
    
    cursor.execute("""
        SELECT * FROM rumor_candidates 
        WHERE fetch_time LIKE ? 
        ORDER BY suspicious_score DESC
    """, (f"{date_str}%",))
    
    candidates = []
    for row in cursor.fetchall():
        candidates.append({
            'id': row['id'],
            'claim': row['claim'],
            'source': row['source'],
            'suspicious_score': row['suspicious_score'],
            'reason': row['reason'],
            'fetch_time': row['fetch_time'],
            'checked': bool(row['checked']),
            'check_result': row['check_result'],
            'check_time': row['check_time']
        })
    
    conn.close()
    return candidates


def update_rumor_check(candidate_id: int, check_result: str):
    """Update rumor candidate with check result"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    cursor.execute(
        "UPDATE rumor_candidates SET checked = 1, check_result = ?, check_time = ? WHERE id = ?",
        (check_result, now, candidate_id)
    )
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def add_rumor_check(claim: str, result: str, evidence: str = None):
    """Add a rumor check record"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    cursor.execute(
        "INSERT INTO rumor_checks (claim, result, evidence, created_at) VALUES (?, ?, ?, ?)",
        (claim, result, evidence, now)
    )
    conn.commit()
    conn.close()
    return cursor.lastrowid


def get_all_rumor_candidates():
    """Get all rumor candidates ordered by fetch_time DESC"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM rumor_candidates ORDER BY fetch_time DESC")
    
    candidates = []
    for row in cursor.fetchall():
        candidates.append({
            'id': row['id'],
            'claim': row['claim'],
            'source': row['source'],
            'suspicious_score': row['suspicious_score'],
            'reason': row['reason'],
            'fetch_time': row['fetch_time'],
            'checked': bool(row['checked']),
            'check_result': row['check_result'],
            'check_time': row['check_time']
        })
    
    conn.close()
    return candidates


if __name__ == "__main__":
    init_db()