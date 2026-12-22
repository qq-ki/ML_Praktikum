import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
import numpy as np

def value_iteration(env, gamma=0.999, theta=1e-8):
    V = np.zeros(env.observation_space.n)
    while True:
        delta = 0
        for s in range(env.observation_space.n):
            v = V[s]
            q_values = np.zeros(env.action_space.n)
            for a in range(env.action_space.n):
                for prob, next_state, reward, done in env.unwrapped.P[s][a]:
                    # custom reward for vi to match q-learning if needed, but let's just use standard to find max probability of winning
                    # To find max probability of winning, we set reward=1 at goal, 0 elsewhere, gamma=1
                    r = 1.0 if reward == 1 else 0.0
                    q_values[a] += prob * (r + (1.0 if not done else 0.0) * gamma * V[next_state])
            V[s] = np.max(q_values)
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    
    # Extract policy
    policy = np.zeros(env.observation_space.n, dtype=int)
    for s in range(env.observation_space.n):
        q_values = np.zeros(env.action_space.n)
        for a in range(env.action_space.n):
            for prob, next_state, reward, done in env.unwrapped.P[s][a]:
                r = 1.0 if reward == 1 else 0.0
                q_values[a] += prob * (r + (1.0 if not done else 0.0) * gamma * V[next_state])
        policy[s] = np.argmax(q_values)
    return V, policy

def evaluate_policy(env, policy, episodes=10000):
    wins = 0
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        while not done:
            action = policy[state]
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if done and reward == 1:
                wins += 1
    return wins / episodes

if __name__ == "__main__":
    np.random.seed(42)
    # Generate 10 random maps and see their max win rate
    win_rates = []
    for i in range(10):
        random_map = generate_random_map(size=8, p=0.8)
        env = gym.make('FrozenLake-v1', desc=random_map, is_slippery=True)
        V, policy = value_iteration(env, gamma=0.999) # gamma close to 1 optimizes for win probability
        win_rate = evaluate_policy(env, policy, episodes=1000)
        win_rates.append(win_rate)
        print(f"Map {i+1} optimal win rate: {win_rate*100:.2f}%")
        
    print(f"Average optimal win rate: {np.mean(win_rates)*100:.2f}%")

