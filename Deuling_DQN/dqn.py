"""
深度Q网络 - 用于估算状态-动作对的Q值
"""
import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, enable_dueling_dqn=True):
        """初始化网络结构"""
        super(DQN, self).__init__()
        self.enable_dueling_dqn = enable_dueling_dqn
        self.fc1 = nn.Linear(state_dim, hidden_dim)   # 输入层
        if self.enable_dueling_dqn:
            # 值网络
            self.fc_value = nn.Linear(hidden_dim, 256)
            self.value = nn.Linear(256, 1)
            # 动作价值网络
            self.fc_adv = nn.Linear(hidden_dim, 256)
            self.adv = nn.Linear(256, action_dim)
        else:
            self.output = nn.Linear(hidden_dim, action_dim)  # 输出层

    def forward(self, x):
        """前向传播"""
        x = F.relu(self.fc1(x))  # ReLU激活
        if self.enable_dueling_dqn:
            # 值网络
            v = F.relu(self.fc_value(x))
            V = self.value(v)
            # 动作价值网络
            a = F.relu(self.fc_adv(x))
            A = self.adv(a)
            # 计算Q
            Q = V + A - torch.mean(A, dim=-1, keepdim=True)
        else:
            Q = self.output(x)
        return Q
    
# 测试代码
if __name__ == '__main__':
    state_dim = 12
    action_dim = 2
    net = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)
    output = net(state)
    print(output)