from typing import List
from fastapi import WebSocket

class AlertNotifier:
    """
    Manages active WebSocket connections to broadcast live call metrics,
    system state changes, and anti-spoofing alerts to all connected admin dashboards.
    """
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        """
        Accepts and stores a new client WebSocket connection.
        """
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        """
        Removes a client WebSocket connection from the active pool.
        """
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        """
        Sends a JSON-serializable message to all active dashboard clients.
        Automatically cleans up disconnected sockets.
        """
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
                
        # Clean up failed connections
        for conn in disconnected:
            self.disconnect(conn)
            
    async def send_to_socket(self, websocket: WebSocket, message: dict):
        """
        Sends a message to a single specific client WebSocket.
        """
        try:
            await websocket.send_json(message)
        except Exception:
            self.disconnect(websocket)
