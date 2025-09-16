import gymnasium as gym
from gymnasium import spaces
import numpy as np
import asyncio
import websockets
import json
import threading
from queue import Queue
from functools import partial


class WebSocketEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(self, port=8765):
        super(WebSocketEnv, self).__init__()

        # Action space: 4 discrete actions
        self.action_space = spaces.Discrete(4)

        # Observation space
        self.observation_space = spaces.Box(
            low=np.array([-1.5, -1.5, -5.0, -5.0, -np.pi, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 1.5, 5.0, 5.0, np.pi, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.port = port
        self.server_thread = None
        self.websocket = None

        self.command_queue = Queue()
        self.response_queue = Queue()

        self._start_server()

    @staticmethod
    async def _server_logic(websocket, _path, command_queue, response_queue, env_ref):
        """Handles WebSocket communication with React client."""
        print("✅ React client connected.")
        env_ref.websocket = websocket  # mark as connected

        try:
            while True:
                command = command_queue.get()

                if command.get("type") == "shutdown":
                    break

                try:
                    await websocket.send(json.dumps(command))
                    message = await websocket.recv()
                    data = json.loads(message)
                    response_queue.put(data)
                except Exception as e:
                    print(f"Error during step: {e}")
                    response_queue.put({"error": "server_error"})

        except websockets.exceptions.ConnectionClosed:
            print("❌ React client disconnected.")
        except Exception as e:
            print(f"Critical server error: {e}")
        finally:
            response_queue.put({"error": "client_disconnected"})
            env_ref.websocket = None

    def _start_server_in_thread(self):
        async def main():
            handler = partial(
                self._server_logic,
                command_queue=self.command_queue,
                response_queue=self.response_queue,
                env_ref=self,
            )
            async with websockets.serve(handler, "localhost", self.port):
                await asyncio.Future()  # run forever

        asyncio.run(main())

    def _start_server(self):
        self.server_thread = threading.Thread(
            target=self._start_server_in_thread, daemon=True
        )
        self.server_thread.start()
        print(f"🚀 WebSocket server started on ws://localhost:{self.port}. Waiting for React app...")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # wait until client connects
        while not self.websocket:
            pass

        self.command_queue.put({"type": "reset"})
        response = self.response_queue.get()

        observation = np.array(response["state"], dtype=np.float32)
        info = {}
        return observation, info

    def step(self, action):
        self.command_queue.put({"type": "action", "action": int(action)})
        response = self.response_queue.get()

        observation = np.array(response["state"], dtype=np.float32)
        reward = response["reward"]
        done = response["done"]
        info = {}
        truncated = False
        return observation, reward, done, truncated, info

    def close(self):
        if self.websocket:
            self.command_queue.put({"type": "shutdown"})
            self.server_thread.join()
        print("WebSocket server shut down.")
