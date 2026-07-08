"""
Folder Manager - 用户自定义文件夹管理模块
"""
import sqlite3
import uuid
from datetime import datetime
from typing import List, Dict, Optional

DATABASE = "scitruth.db"
DEFAULT_FOLDER_NAME = "未分类"


def get_db():
    """Get database connection with row factory"""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_folders():
    """Initialize folders tables if not exists"""
    conn = get_db()
    cursor = conn.cursor()
    
    # 创建文件夹表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS folders (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            user_id TEXT DEFAULT 'default',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # 创建会话-文件夹关联表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS session_folders (
            session_id TEXT PRIMARY KEY,
            folder_id TEXT NOT NULL,
            added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(session_id) REFERENCES sessions(id),
            FOREIGN KEY(folder_id) REFERENCES folders(id)
        )
    """)
    
    # 确保默认的"未分类"文件夹存在
    ensure_default_folder()
    
    conn.commit()
    conn.close()


def ensure_default_folder() -> str:
    """确保默认的'未分类'文件夹存在，返回其ID"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("SELECT id FROM folders WHERE name = ? AND user_id = ?", 
                   (DEFAULT_FOLDER_NAME, 'default'))
    row = cursor.fetchone()
    
    if row:
        folder_id = row['id']
    else:
        folder_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        cursor.execute("""
            INSERT INTO folders (id, name, user_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
        """, (folder_id, DEFAULT_FOLDER_NAME, 'default', now, now))
        conn.commit()
    
    conn.close()
    return folder_id


def create_folder(name: str, user_id: str = 'default') -> Dict:
    """
    创建新文件夹
    
    Args:
        name: 文件夹名称
        user_id: 用户ID，默认为'default'
    
    Returns:
        文件夹信息字典
    """
    # 检查同名文件夹是否已存在
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("SELECT id FROM folders WHERE name = ? AND user_id = ?", 
                   (name, user_id))
    if cursor.fetchone():
        conn.close()
        raise ValueError(f"文件夹 '{name}' 已存在")
    
    folder_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    
    cursor.execute("""
        INSERT INTO folders (id, name, user_id, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?)
    """, (folder_id, name, user_id, now, now))
    
    conn.commit()
    conn.close()
    
    return {
        "id": folder_id,
        "name": name,
        "user_id": user_id,
        "created_at": now,
        "updated_at": now
    }


def get_folder(folder_id: str) -> Optional[Dict]:
    """获取单个文件夹信息"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM folders WHERE id = ?", (folder_id,))
    row = cursor.fetchone()
    
    conn.close()
    
    if row:
        return {
            "id": row['id'],
            "name": row['name'],
            "user_id": row['user_id'],
            "created_at": row['created_at'],
            "updated_at": row['updated_at']
        }
    return None


def get_all_folders(user_id: str = 'default') -> List[Dict]:
    """获取用户所有文件夹"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT f.*, COUNT(sf.session_id) as session_count
        FROM folders f
        LEFT JOIN session_folders sf ON f.id = sf.folder_id
        WHERE f.user_id = ?
        GROUP BY f.id
        ORDER BY f.created_at ASC
    """, (user_id,))
    
    rows = cursor.fetchall()
    conn.close()
    
    folders = []
    for row in rows:
        folders.append({
            "id": row['id'],
            "name": row['name'],
            "user_id": row['user_id'],
            "created_at": row['created_at'],
            "updated_at": row['updated_at'],
            "session_count": row['session_count']
        })
    
    return folders


def update_folder(folder_id: str, name: str) -> Optional[Dict]:
    """
    重命名文件夹
    
    Args:
        folder_id: 文件夹ID
        name: 新名称
    
    Returns:
        更新后的文件夹信息
    """
    conn = get_db()
    cursor = conn.cursor()
    
    # 检查新名称是否与其他文件夹冲突
    cursor.execute("""
        SELECT id FROM folders WHERE name = ? AND id != ? AND user_id = (
            SELECT user_id FROM folders WHERE id = ?
        )
    """, (name, folder_id, folder_id))
    
    if cursor.fetchone():
        conn.close()
        raise ValueError(f"文件夹 '{name}' 已存在")
    
    now = datetime.utcnow().isoformat()
    
    cursor.execute("""
        UPDATE folders SET name = ?, updated_at = ? WHERE id = ?
    """, (name, now, folder_id))
    
    if cursor.rowcount == 0:
        conn.close()
        return None
    
    conn.commit()
    conn.close()
    
    return get_folder(folder_id)


def delete_folder(folder_id: str) -> bool:
    """
    删除文件夹，将其中的会话移至"未分类"
    
    Args:
        folder_id: 文件夹ID
    
    Returns:
        是否删除成功
    """
    # 获取默认文件夹ID
    default_folder_id = ensure_default_folder()
    
    if folder_id == default_folder_id:
        raise ValueError("不能删除'未分类'文件夹")
    
    conn = get_db()
    cursor = conn.cursor()
    
    # 将该文件夹下的所有会话移至未分类
    cursor.execute("""
        UPDATE session_folders 
        SET folder_id = ?, added_at = ? 
        WHERE folder_id = ?
    """, (default_folder_id, datetime.utcnow().isoformat(), folder_id))
    
    # 删除文件夹
    cursor.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
    
    if cursor.rowcount == 0:
        conn.close()
        return False
    
    conn.commit()
    conn.close()
    return True


def get_session_folder(session_id: str) -> Optional[Dict]:
    """获取会话所在的文件夹"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT f.* FROM folders f
        JOIN session_folders sf ON f.id = sf.folder_id
        WHERE sf.session_id = ?
    """, (session_id,))
    
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {
            "id": row['id'],
            "name": row['name'],
            "user_id": row['user_id'],
            "created_at": row['created_at'],
            "updated_at": row['updated_at']
        }
    return None


def assign_session_to_folder(session_id: str, folder_id: str) -> bool:
    """
    将会话分配到指定文件夹
    
    Args:
        session_id: 会话ID
        folder_id: 文件夹ID
    
    Returns:
        是否分配成功
    """
    conn = get_db()
    cursor = conn.cursor()
    
    # 检查文件夹是否存在
    cursor.execute("SELECT id FROM folders WHERE id = ?", (folder_id,))
    if not cursor.fetchone():
        conn.close()
        raise ValueError("文件夹不存在")
    
    now = datetime.utcnow().isoformat()
    
    # 更新或插入关联记录
    cursor.execute("""
        INSERT OR REPLACE INTO session_folders 
        (session_id, folder_id, added_at)
        VALUES (?, ?, ?)
    """, (session_id, folder_id, now))
    
    conn.commit()
    conn.close()
    return True


def get_sessions_in_folder(folder_id: str) -> List[Dict]:
    """获取文件夹内的所有会话"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT s.* FROM sessions s
        JOIN session_folders sf ON s.id = sf.session_id
        WHERE sf.folder_id = ?
        ORDER BY s.created_at DESC
    """, (folder_id,))
    
    rows = cursor.fetchall()
    conn.close()
    
    sessions = []
    for row in rows:
        sessions.append({
            "id": row['id'],
            "created_at": row['created_at'],
            "updated_at": row['updated_at'],
            "metadata": row['metadata']
        })
    
    return sessions


def export_folder_to_markdown(folder_id: str) -> str:
    """导出文件夹内所有会话为 Markdown"""
    folder = get_folder(folder_id)
    if not folder:
        raise ValueError("文件夹不存在")
    
    sessions = get_sessions_in_folder(folder_id)
    
    md_content = f"# {folder['name']}\n\n"
    md_content += f"导出时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    md_content += f"会话数量: {len(sessions)}\n\n"
    md_content += "---\n\n"
    
    for session in sessions:
        md_content += f"## 会话 {session['id'][:8]}...\n\n"
        md_content += f"创建时间: {session['created_at']}\n"
        md_content += f"更新时间: {session['updated_at']}\n"
        if session['metadata']:
            md_content += f"元数据: {session['metadata']}\n"
        md_content += "\n---\n\n"
    
    return md_content


def get_folder_stats(user_id: str = 'default') -> Dict:
    """获取用户文件夹统计信息"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT COUNT(*) as total_folders FROM folders WHERE user_id = ?
    """, (user_id,))
    total_folders = cursor.fetchone()['total_folders']
    
    cursor.execute("""
        SELECT COUNT(DISTINCT sf.session_id) as total_sessions
        FROM session_folders sf
        JOIN folders f ON sf.folder_id = f.id
        WHERE f.user_id = ?
    """, (user_id,))
    total_sessions = cursor.fetchone()['total_sessions']
    
    conn.close()
    
    return {
        "total_folders": total_folders,
        "total_sessions": total_sessions
    }


# 初始化
if __name__ == "__main__":
    init_folders()
    print("文件夹管理模块初始化完成")
    
    # 测试功能
    # 创建测试文件夹
    try:
        folder = create_folder("测试文件夹")
        print(f"创建文件夹: {folder}")
        
        # 获取所有文件夹
        folders = get_all_folders()
        print(f"所有文件夹: {folders}")
        
        # 重命名
        updated = update_folder(folder['id'], "测试文件夹_重命名")
        print(f"重命名后: {updated}")
        
        # 删除
        deleted = delete_folder(folder['id'])
        print(f"删除成功: {deleted}")
        
        # 再次获取所有文件夹
        folders = get_all_folders()
        print(f"删除后文件夹: {folders}")
        
    except Exception as e:
        print(f"错误: {e}")