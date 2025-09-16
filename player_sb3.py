from stable_baselines3 import PPO
from gym_wrapper import WebSocketEnv

# 1. Load the trained model
print("💾 Loading trained model...")
model = PPO.load("lander_ppo_sb3")
print("✅ Model loaded.")

# 2. Create the environment on the correct player port
# --- KEY CHANGE: Tell the environment to use port 8766 ---
env = WebSocketEnv(port=8766)
obs, _ = env.reset()

# 3. Run the game loop
print("🤖 Bot is ready. Switch to Bot Mode in the browser.")
while True:
    # deterministic=True makes the agent always choose the best action
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    if done:
        print("Episode finished. Resetting for new game...")
        obs, _ = env.reset()