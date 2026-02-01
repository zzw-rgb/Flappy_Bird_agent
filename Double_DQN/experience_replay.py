"""
经验回放缓冲区 - 用于存储和随机采样智能体的经验数据
"""
from collections import deque
import random

class ReplayMemory():
    def __init__(self, maxlen, seed=None):
        """初始化缓冲区"""
        self.memory = deque([], maxlen=maxlen)
        if seed is not None:
            random.seed(seed)

    def append(self, transition):
        """添加经验数据"""
        self.memory.append(transition)

    def sample(self, sample_size):
        """随机采样经验数据"""
        return random.sample(self.memory, sample_size)
    
    def __len__(self):
        """返回缓冲区大小"""
        return len(self.memory)