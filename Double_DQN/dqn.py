"""
DQN 网络结构。

输入：状态向量（state）
输出：每个动作对应的 Q 值（Q(s, a)）
"""
import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        """初始化网络结构。

        Args:
            state_dim: 状态维度
            action_dim: 动作数量
            hidden_dim: 隐藏层宽度
        """
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)   # 特征提取
        self.fc2 = nn.Linear(hidden_dim, action_dim)  # 输出各动作 Q 值

    def forward(self, x):
        """前向传播：计算 Q 值。"""
        x = F.relu(self.fc1(x))  # ReLU 激活
        return self.fc2(x)
    
# 测试代码
if __name__ == '__main__':
    state_dim = 12
    action_dim = 2
    net = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)
    output = net(state)
    print(output)