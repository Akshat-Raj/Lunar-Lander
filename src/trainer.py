import asyncio
import websockets
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# --- 1. Hyperparameters ---
STATE_SIZE = 6
ACTION_SIZE = 4
LEARNING_RATE = 0.0005
GAMMA = 0.99                # Discount factor for future rewards
PPO_EPOCHS = 4              # Number of times to update on the same batch of data
PPO_CLIP = 0.2              # Clipping parameter for PPO
UPDATE_TIMESTEPS = 2000     # Update the policy every N timesteps
MAX_TIMESTEPS = 100000      # Total timesteps for training

# --- 2. PPO Memory Buffer ---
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

# --- 3. The Actor-Critic Network ---
class ActorCritic(nn.Module):
    def __init__(self):
        super(ActorCritic, self).__init__()
        # Shared layers
        self.shared_layer1 = nn.Linear(STATE_SIZE, 64)
        self.shared_layer2 = nn.Linear(64, 64)
        
        # Actor head (outputs action probabilities)
        self.actor_head = nn.Linear(64, ACTION_SIZE)
        
        # Critic head (outputs state value)
        self.critic_head = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.shared_layer1(x))
        x = torch.relu(self.shared_layer2(x))
        
        action_logits = self.actor_head(x)
        state_value = self.critic_head(x)
        
        return action_logits, state_value

# --- 4. The PPO Agent ---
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
        # Calculate discounted rewards (rewards-to-go)
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (GAMMA * discounted_reward)
            rewards.insert(0, discounted_reward)
        
        rewards = torch.tensor(rewards, dtype=torch.float32)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        # Convert lists to tensors
        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach()
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach()
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach()

        # Update policy for PPO_EPOCHS
        for _ in range(PPO_EPOCHS):
            # Evaluate old actions and values
            action_logits, state_values = self.policy(old_states)
            dist = torch.distributions.Categorical(logits=action_logits)
            logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy()
            state_values = torch.squeeze(state_values)

            # Calculate advantage
            advantages = rewards - state_values.detach()

            # Calculate ratio (pi_theta / pi_theta_old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Calculate surrogate loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - PPO_CLIP, 1 + PPO_CLIP) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.criterion(state_values, rewards) - 0.01 * dist_entropy

            # Backpropagate
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
        
        # Copy new weights to old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

# --- 5. Main Training Loop ---
async def train(websocket):
    agent = PPOAgent()
    memory = Memory()
    timestep_counter = 0
    episode_counter = 0
    running_reward = 0

    print("🚀 Starting PPO training...")
    while timestep_counter < MAX_TIMESTEPS:
        await websocket.send(json.dumps({"type": "new_episode"}))
        episode_reward = 0
        
        while True:
            timestep_counter += 1
            message = json.loads(await websocket.recv())

            if message.get('type') == 'state':
                state = message['state']
                action = agent.select_action(state, memory)
                await websocket.send(json.dumps({"type": "action", "action": action}))

            elif message.get('type') == 'game_over':
                score = message['score']
                memory.rewards.append(score)
                memory.is_terminals.append(True)
                episode_reward = score
                break
        
        episode_counter += 1
        running_reward += episode_reward
        
        # Update if it's time
        if timestep_counter % UPDATE_TIMESTEPS == 0:
            print(f"Timestep: {timestep_counter} | Updating policy...")
            agent.update(memory)
            memory.clear()

        if episode_counter % 20 == 0:
            avg_reward = running_reward / 20
            print(f"Episode: {episode_counter} | Timestep: {timestep_counter} | Avg Reward (last 20): {avg_reward:.2f}")
            running_reward = 0

    print("\n✅ ===== TRAINING COMPLETE =====")
    torch.save(agent.policy.state_dict(), 'lander_ppo_pytorch.pth')
    print("💾 Model saved as lander_ppo_pytorch.pth")

# --- WebSocket Server Setup ---
async def handler(websocket):
    await train(websocket)

async def main():
    port = 8765
    async with websockets.serve(handler, "localhost", port):
        print(f"PPO Training Server is running on ws://localhost:{port}")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())