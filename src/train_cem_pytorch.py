import asyncio
import websockets
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# --- 1. Define the Neural Network with PyTorch ---
STATE_SIZE = 6
ACTION_SIZE = 4

class CEMNet(nn.Module):
    def __init__(self):
        super(CEMNet, self).__init__()
        self.layer1 = nn.Linear(STATE_SIZE, 32)
        self.layer2 = nn.Linear(32, 32)
        self.layer3 = nn.Linear(32, ACTION_SIZE)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = torch.softmax(self.layer3(x), dim=-1)
        return x

# --- 2. CEM Hyperparameters ---
EPISODE_BATCH_SIZE = 100
ELITE_PERCENTILE = 70
TRAINING_ITERATIONS = 50
LEARNING_RATE = 0.01

# --- 3. The Main CEM Training Loop ---
async def cem_trainer(websocket, path):
    model = CEMNet()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    print("PyTorch CEM Trainer Initialized. Waiting for client to connect...")

    for i in range(TRAINING_ITERATIONS):
        batch_states, batch_actions, batch_scores = [], [], []

        print(f"\n===== ITERATION {i+1}/{TRAINING_ITERATIONS} =====")
        
        # --- Generate a batch of episodes ---
        for j in range(EPISODE_BATCH_SIZE):
            await websocket.send(json.dumps({"type": "new_episode"}))
            episode_states, episode_actions, episode_score = [], [], 0
            
            while True:
                message = json.loads(await websocket.recv())
                
                if message['type'] == 'game_over':
                    episode_score = message['score']
                    break
                
                state = torch.FloatTensor(message['state']).unsqueeze(0)
                
                # Use the model to predict an action
                with torch.no_grad(): # Disable gradient calculation for inference
                    action_probs = model(state)
                    dist = Categorical(action_probs)
                    action = dist.sample()

                episode_states.append(state.numpy().flatten())
                episode_actions.append(action.item())
                
                await websocket.send(json.dumps({"type": "action", "action": action.item()}))

            batch_states.append(episode_states)
            batch_actions.append(episode_actions)
            batch_scores.append(episode_score)
            print(f"Episode {j+1}/{EPISODE_BATCH_SIZE} finished with score: {episode_score}")

        # --- Select the elite episodes ---
        score_threshold = np.percentile(batch_scores, ELITE_PERCENTILE)
        elite_states, elite_actions = [], []
        
        for j, score in enumerate(batch_scores):
            if score >= score_threshold:
                elite_states.extend(batch_states[j])
                elite_actions.extend(batch_actions[j])

        if not elite_states:
            print("No elite episodes found, skipping training.")
            continue
            
        print(f"Average score: {np.mean(batch_scores):.2f}, Threshold: {score_threshold:.2f}")
        print(f"Training on {len(elite_states)} elite samples...")

        # --- Train the model on the elite episodes ---
        elite_states_tensor = torch.FloatTensor(np.array(elite_states))
        elite_actions_tensor = torch.LongTensor(np.array(elite_actions))
        
        # PyTorch training loop
        model.train() # Set the model to training mode
        optimizer.zero_grad()
        outputs = model(elite_states_tensor)
        loss = criterion(outputs, elite_actions_tensor)
        loss.backward()
        optimizer.step()

    print("\n===== TRAINING COMPLETE =====")
    # You can save the model's state dictionary here
    # torch.save(model.state_dict(), 'lander_cem_pytorch.pth')

# --- WebSocket Server Setup ---
start_server = websockets.serve(cem_trainer, "localhost", 8765)
asyncio.get_event_loop().run_until_complete(start_server)
asyncio.get_event_loop().run_forever()