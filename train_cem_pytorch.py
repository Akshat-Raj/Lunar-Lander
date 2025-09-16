import asyncio
import websockets
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# --- 1. Hyperparameters (Final Version) ---
STATE_SIZE = 7
ACTION_SIZE = 4
LEARNING_RATE = 0.0002
GAMMA = 0.99
GAE_LAMBDA = 0.95           # Lambda parameter for GAE
PPO_EPOCHS = 10
PPO_CLIP = 0.2
UPDATE_TIMESTEPS = 4000
MAX_TIMESTEPS = 300000

# --- 2. PPO Memory Buffer (Unchanged) ---
class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

# --- 3. The Actor-Critic Network (Increased Capacity) ---
class ActorCritic(nn.Module):
    def __init__(self):
        super(ActorCritic, self).__init__()
        # --- WIDER LAYERS for more learning capacity ---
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

# --- 4. The PPO Agent (With GAE) ---
class PPOAgent:
    def __init__(self):
        self.policy = ActorCritic()
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)
        self.policy_old = ActorCritic()
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.criterion = nn.MSELoss()

    def select_action(self, state, memory):
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action_logits, _ = self.policy_old(state)
        dist = torch.distributions.Categorical(logits=action_logits)
        action = dist.sample()
        memory.states.append(state)
        memory.actions.append(action)
        memory.logprobs.append(dist.log_prob(action))
        return action.item()

    def update(self, memory):
        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach()
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach()
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach()

        # --- KEY CHANGE: Generalized Advantage Estimation (GAE) ---
        with torch.no_grad():
            _, state_values = self.policy_old(old_states)
            state_values = torch.squeeze(state_values)
            
            advantages = torch.zeros_like(torch.tensor(memory.rewards))
            last_gae_lam = 0
            for t in reversed(range(len(memory.rewards))):
                if t == len(memory.rewards) - 1:
                    next_non_terminal = 1.0 - memory.is_terminals[t]
                    next_value = 0
                else:
                    next_non_terminal = 1.0 - memory.is_terminals[t+1]
                    next_value = state_values[t+1]
                
                delta = torch.tensor(memory.rewards[t]) + GAMMA * next_value * next_non_terminal - state_values[t]
                advantages[t] = last_gae_lam = delta + GAMMA * GAE_LAMBDA * next_non_terminal * last_gae_lam
        
        rewards_to_go = advantages + state_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)
        
        total_loss = 0
        for _ in range(PPO_EPOCHS):
            action_logits, new_state_values = self.policy(old_states)
            dist = torch.distributions.Categorical(logits=action_logits)
            logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy()
            new_state_values = torch.squeeze(new_state_values)
            
            ratios = torch.exp(logprobs - old_logprobs.detach())
            
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - PPO_CLIP, 1 + PPO_CLIP) * advantages
            
            loss = -torch.min(surr1, surr2) + 0.5 * self.criterion(new_state_values, rewards_to_go) - 0.01 * dist_entropy
            
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            total_loss += loss.mean().item()
        
        self.policy_old.load_state_dict(self.policy.state_dict())
        return total_loss / PPO_EPOCHS

# --- Main Training Loop and WebSocket Server (Unchanged) ---
async def train(websocket):
    agent = PPOAgent()
    memory = Memory()
    timestep_counter = 0
    episode_counter = 0

    print("🚀 Starting PPO training with GAE...")
    while timestep_counter < MAX_TIMESTEPS:
        await websocket.send(json.dumps({"type": "new_episode"}))
        is_first_step = True
        
        while True:
            timestep_counter += 1
            message = json.loads(await websocket.recv())

            if message.get('type') == 'state' or message.get('type') == 'game_over':
                if not is_first_step:
                    reward = message['reward']
                    memory.rewards.append(reward)
                    memory.is_terminals.append(message.get('type') == 'game_over')

                if message.get('type') == 'game_over':
                    break

                is_first_step = False
                state = message['state']
                action = agent.select_action(state, memory)
                await websocket.send(json.dumps({"type": "action", "action": action}))
        
        episode_counter += 1
        
        if len(memory.states) >= UPDATE_TIMESTEPS:
            avg_loss = agent.update(memory)
            memory.clear()
            print(f"--- Timestep: {timestep_counter} | Policy Updated | Avg Loss: {avg_loss:.4f} ---")

        if episode_counter % 50 == 0:
            print(f"Episode: {episode_counter} | Timestep: {timestep_counter}")
            torch.save(agent.policy.state_dict(), 'lander_ppo_pytorch.pth')
            print(f"💾 Checkpoint saved at episode {episode_counter}")

    print("\n✅ ===== TRAINING COMPLETE =====")
    torch.save(agent.policy.state_dict(), 'lander_ppo_pytorch.pth')
    print("💾 Model saved as lander_ppo_pytorch.pth")

async def handler(websocket):
    await train(websocket)

async def main():
    port = 8765
    async with websockets.serve(handler, "localhost", port):
        print(f"PPO Training Server is running on ws://localhost:{port}")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())