import unittest
import threading
import time
import asyncio
import numpy as np
import uvicorn
import websockets
import json

from services.api_gateway.main import app

class TestLatencyBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Start FastAPI server on a test port in a background thread
        cls.server_port = 8011
        cls.server_thread = threading.Thread(
            target=uvicorn.run,
            args=(app,),
            kwargs={"host": "127.0.0.1", "port": cls.server_port, "log_level": "error"},
            daemon=True
        )
        cls.server_thread.start()
        # Give the server a moment to start
        time.sleep(1.5)

    def test_websocket_streaming_latency(self):
        """
        Connects to the WebSocket stream, sends 10 consecutive chunks of 
        audio (500ms duration each at 16kHz mono), and measures processing latency.
        """
        async def run_client():
            url = f"ws://127.0.0.1:{self.server_port}/ws/stream?session_id=latency_test_session&caller=Alice"
            latencies = []
            
            async with websockets.connect(url) as ws:
                # 500ms chunk at 16kHz is 8000 samples. 
                # 16-bit PCM = 2 bytes per sample = 16000 bytes.
                dummy_pcm_chunk = np.zeros(8000, dtype=np.int16).tobytes()
                
                # Send 10 chunks and record roundtrip latency
                for _ in range(10):
                    start_time = time.time()
                    await ws.send(dummy_pcm_chunk)
                    
                    # Wait for verdict report
                    response = await ws.recv()
                    end_time = time.time()
                    
                    rtt_ms = (end_time - start_time) * 1000.0
                    latencies.append(rtt_ms)
                    
                    # Sleep to simulate real-time interval (e.g. 100ms)
                    await asyncio.sleep(0.1)
            
            return latencies

        # Run async client loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        latencies = loop.run_until_complete(run_client())
        loop.close()

        avg_latency = np.mean(latencies)
        print(f"\n[BENCHMARK] Total Chunks Streamed: {len(latencies)}")
        print(f"[BENCHMARK] Average Round-Trip Latency: {avg_latency:.2f} ms")
        print(f"[BENCHMARK] Min Latency: {np.min(latencies):.2f} ms")
        print(f"[BENCHMARK] Max Latency: {np.max(latencies):.2f} ms")
        
        # Verify latency target (≤250ms for local runs)
        self.assertLess(avg_latency, 250.0, "Average round-trip latency exceeded 250ms limit!")

if __name__ == '__main__':
    unittest.main()
