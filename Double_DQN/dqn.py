"""
深度Q网络 - 用于估算状态-动作对的Q值
"""
import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        """初始化网络结构"""
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)   # 输入层
        self.fc2 = nn.Linear(hidden_dim, action_dim)  # 输出层

    def forward(self, x):
        """前向传播"""
        x = F.relu(self.fc1(x))  # ReLU激活
        return self.fc2(x)
    
# 测试代码
if __name__ == '__main__':
    state_dim = 12
    action_dim = 2
    net = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)
    output = net(state)
    print(output)