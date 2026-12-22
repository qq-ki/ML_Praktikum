import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
from collections import deque

def is_valid_map(map_desc):
    # BFS to check if there's a path from S to G
    m = [list(row) for row in map_desc]
    start = (0, 0)
    queue = deque([start])
    visited = set([start])
    
    rows = len(m)
    cols = len(m[0])
    
    while queue:
        r, c = queue.popleft()
        if m[r][c] == 'G':
            return True
            
        for dr, dc in [(0,1), (1,0), (0,-1), (-1,0)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                if m[nr][nc] != 'H':
                    visited.add((nr, nc))
                    queue.append((nr, nc))
    return False

solvable_count = 0
for _ in range(100):
    desc = generate_random_map(size=8, p=0.8)
    if is_valid_map(desc):
        solvable_count += 1
        
print(f"Solvable maps out of 100: {solvable_count}")
