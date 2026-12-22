import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
import numpy as np

def train_agent():
    # 8x8 Grid with 20% holes (p=0.8 for frozen tiles)
    random_map = generate_random_map(size=8, p=0.8)
    
    # Create environment
    # Using is_slippery=True makes it stochastic (ice is slippery).
    # Guck mal hier, ob du auf slippery true umgestellt kriegst
    env = gym.make('FrozenLake-v1', desc=random_map, is_slippery=True, render_mode="ansi")
    
    # Q-Learning parameters
    learning_rate = 0.1
    discount_factor = 0.99
    episodes = 250000
    max_steps = 200
    
    # Exploration parameters
    exploration_rate = 1.0
    max_exploration_rate = 1.0
    min_exploration_rate = 0.01
    exploration_decay_rate = 0.00003
    
    # Initialize Q-table
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    
    print("Training started...")
    
    rewards_all_episodes = []
    
    for episode in range(episodes):
        state, info = env.reset()
        done = False
        rewards_current_episode = 0
        
        for step in range(max_steps):
            # Exploration-exploitation trade-off
            exploration_rate_threshold = np.random.uniform(0, 1)
            if exploration_rate_threshold > exploration_rate:
                action = np.argmax(q_table[state, :]) 
            else:
                action = env.action_space.sample()
                
            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Custom Rewards for faster learning on 8x8 (stochastic)
            if done and reward == 0:
                custom_reward = -0.5  # Slight penalty for falling in a hole
            elif done and reward == 1:
                custom_reward = 1.0  # Reached goal
            else:
                custom_reward = 0.0  # Normal step (no penalty needed with discount)
            
            # Update Q-table
            q_table[state, action] = q_table[state, action] * (1 - learning_rate) + \
                learning_rate * (custom_reward + discount_factor * np.max(q_table[new_state, :]))
                
            state = new_state
            rewards_current_episode += reward
            
            if done:
                break
                
        # Exploration rate decay
        exploration_rate = min_exploration_rate + \
            (max_exploration_rate - min_exploration_rate) * np.exp(-exploration_decay_rate * episode)
            
        rewards_all_episodes.append(rewards_current_episode)
        
        if (episode + 1) % 2000 == 0:
            print(f"Episode {episode + 1}: Win rate over last 1000 episodes = {np.mean(rewards_all_episodes[-1000:]) * 100:.2f}%")
            
    print("Training finished.\n")
    
    return q_table, env, random_map

def test_agent(q_table, random_map):
    print("Testing the trained agent:")
    # Recreate the environment with render_mode="human" for graphical visualization
    env = gym.make('FrozenLake-v1', desc=random_map, is_slippery=True, render_mode="human")
    state, info = env.reset()
    done = False
    
    for step in range(100):
        action = np.argmax(q_table[state, :])
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        state = new_state
        
        if done:
            if reward == 1:
                print("Goal reached! The dwarf successfully crossed the lake.")
            else:
                print("Fell into a hole! The dwarf didn't make it.")
            break
    env.close()

if __name__ == "__main__":
    q_table, env, random_map = train_agent()
    env.close() # Close the training environment
    test_agent(q_table, random_map)
