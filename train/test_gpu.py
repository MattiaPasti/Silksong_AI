import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym

def main():
    print("=== TEST GPU SB3 + TORCH ===")
    print(f"Torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}  cap={torch.cuda.get_device_capability(0)}")

    # Env di prova leggerissimo
    def make_env():
        # Gymnasium drop-in
        env = gym.make("CartPole-v1")
        return env

    env = DummyVecEnv([make_env])

    # Forza l’uso della GPU
    model = PPO("MlpPolicy", env, device="cuda", verbose=1, n_steps=256, batch_size=256, learning_rate=3e-4)

    print("➡️ Mini-training di prova (1000 timesteps) su GPU…")
    model.learn(total_timesteps=1000)
    print("✅ Finito. Device modello:", model.device)

if __name__ == "__main__":
    main()
