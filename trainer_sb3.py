from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from gym_wrapper import WebSocketEnv

# 1. Create the environment on the correct training port
# --- CORRECT: Instantiate the environment here. The class handles the binding. ---
env = WebSocketEnv(port=8765)

# 2. Define the PPO model
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log="./ppo_lander_tensorboard/"
)

# 3. Train the model
print("🚀 Starting training with Stable Baselines3...")
model.learn(total_timesteps=300000)
print("✅ Training complete.")

# 4. Save the trained model
model.save("lander_ppo_sb3")
print("💾 Model saved as lander_ppo_sb3.zip")

env.close()