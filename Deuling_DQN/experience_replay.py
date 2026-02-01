"""
经验回放（Replay Buffer）。

用于存储智能体交互产生的转移数据，并在训练时随机采样以打破序列相关性：
\((s, a, s', r, done)\)
"""
from collections import deque
import random

class ReplayMemory:
    def __init__(self, maxlen, seed=None):
        """初始化回放缓冲区。

        Args:
            maxlen: 最大容量
            seed: 随机种子（可选）
        """
        self.memory = deque([], maxlen=maxlen)
        if seed is not None:
            random.seed(seed)

    def append(self, transition):
        """追加一条转移数据。"""
        self.memory.append(transition)

    def sample(self, sample_size):
        """随机采样一批转移数据。"""
        return random.sample(self.memory, sample_size)
    
    def __len__(self):
        """返回当前缓冲区大小。"""
        return len(self.memory)