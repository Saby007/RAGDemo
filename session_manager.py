"""Session management for multi-user support."""

import json
from typing import Dict, List
from datetime import datetime, timedelta
from collections import defaultdict
import asyncio

# In-memory session store (use Redis in production for scale)
_sessions: Dict[str, Dict] = {}
_session_lock = asyncio.Lock()


class SessionManager:
    """Manages user sessions and conversation history."""
    
    def __init__(self, ttl_minutes: int = 30):
        """Initialize session manager with TTL."""
        self.ttl = timedelta(minutes=ttl_minutes)
    
    async def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """Get conversation history for a session."""
        async with _session_lock:
            session = _sessions.get(session_id)
            if not session:
                return []
            
            # Check if expired
            if datetime.now() - session["last_access"] > self.ttl:
                del _sessions[session_id]
                return []
            
            # Update last access
            session["last_access"] = datetime.now()
            return session["history"]
    
    async def add_message(self, session_id: str, role: str, content: str):
        """Add a message to session history."""
        async with _session_lock:
            if session_id not in _sessions:
                _sessions[session_id] = {
                    "history": [],
                    "last_access": datetime.now()
                }
            
            _sessions[session_id]["history"].append({
                "role": role,
                "content": content
            })
            _sessions[session_id]["last_access"] = datetime.now()
    
    async def clear_session(self, session_id: str):
        """Clear a session."""
        async with _session_lock:
            if session_id in _sessions:
                del _sessions[session_id]
    
    async def cleanup_expired(self):
        """Remove expired sessions."""
        async with _session_lock:
            now = datetime.now()
            expired = [
                sid for sid, data in _sessions.items()
                if now - data["last_access"] > self.ttl
            ]
            for sid in expired:
                del _sessions[sid]


# Global session manager instance
session_manager = SessionManager()
