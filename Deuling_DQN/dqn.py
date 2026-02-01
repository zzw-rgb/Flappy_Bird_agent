"""
Dueling DQN 网络结构（可通过 `enable_dueling_dqn` 切换为普通 DQN）。

输入：状态向量（state）
输出：每个动作对应的 Q 值（Q(s, a)）
"""
import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, enable_dueling_dqn=True):
        """初始化网络结构。

        Args:
            state_dim: 状态维度
            action_dim: 动作数量
            hidden_dim: 隐藏层宽度（共享特征层）
            enable_dueling_dqn: 是否启用 Dueling 结构
        """
        super(DQN, self).__init__()
        self.enable_dueling_dqn = enable_dueling_dqn
        self.fc1 = nn.Linear(state_dim, hidden_dim)   # 共享特征提取层
        if self.enable_dueling_dqn:
            # Value 分支：估计 V(s)
            self.fc_value = nn.Linear(hidden_dim, 256)
            self.value = nn.Linear(256, 1)
            # Advantage 分支：估计 A(s, a)
            self.fc_adv = nn.Linear(hidden_dim, 256)
            self.adv = nn.Linear(256, action_dim)
        else:
            self.output = nn.Linear(hidden_dim, action_dim)  # 普通 DQN 输出层

    def forward(self, x):
        """前向传播：计算 Q 值。"""
        x = F.relu(self.fc1(x))  # ReLU 激活
        if self.enable_dueling_dqn:
            # V(s)
            v = F.relu(self.fc_value(x))
            V = self.value(v)
            # A(s, a)
            a = F.relu(self.fc_adv(x))
            A = self.adv(a)
            # 合成 Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)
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