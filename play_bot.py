import asyncio
import websockets
import json
import torch
import torch.nn as nn

# --- 1. Define the EXACT same Actor-Critic Network (128 neurons) ---
STATE_SIZE = 7
ACTION_SIZE = 4

class ActorCritic(nn.Module):
    def __init__(self):
        super(ActorCritic, self).__init__()
        # --- WIDER LAYERS to match the trained model ---
        self.shared_layer1 = nn.Linear(STATE_SIZE, 128)
        self.shared_layer2 = nn.Linear(128, 128)
        
        self.actor_head = nn.Linear(128, ACTION_SIZE)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.shared_layer1(x))
        x = torch.relu(self.shared_layer2(x))
        action_logits = self.actor_head(x)
        state_value = self.critic_head(x)
        return action_logits, state_value

# --- 2. The Bot Player Handler ---
async def bot_player(websocket):
    print("🤖 Bot player connected to React App.")
    
    model = ActorCritic()
    try:
        model.load_state_dict(torch.load('lander_ppo_pytorch.pth'))
        print("✅ PPO trained model loaded successfully.")
    except Exception as e:
        print(f"❌ ERROR loading model: {e}")
        return

    model.eval()

    try:
        while True:
            message = json.loads(await websocket.recv())
            if message.get('type') == 'state':
                state_data = message['state']
                state = torch.FloatTensor(state_data).unsqueeze(0)
                
                with torch.no_grad():
                    action_logits, _ = model(state)
                    action = torch.argmax(action_logits).item()

                await websocket.send(json.dumps({"type": "action", "action": action}))
    except websockets.exceptions.ConnectionClosed:
        print("Connection with React App closed.")

# --- 3. WebSocket Server Setup ---
async def main():
    port = 8766 
    async with websockets.serve(bot_player, "localhost", port):
        print(f"Bot Player Server is running on ws://localhost:{port}")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())