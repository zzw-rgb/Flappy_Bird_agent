"""
Dueling DQN / Double DQN 智能体训练/评估脚本。

用法：
- 训练：python3 agent.py CartPole1 --train
- 训练：python3 agent.py flappybird1 --train
- 测试（渲染）：python3 agent.py CartPole1
- 测试（渲染）：python3 agent.py flappybird1

说明：
- 超参数来自 `hyperparameters.yml` 中同名配置项。
- 通过 `enable_dueling_dqn` 控制是否启用 Dueling 网络结构。
- 通过 `enable_double_dqn` 控制是否启用 Double DQN 目标值计算。
- 训练产物默认写入 `runs/`：日志（.log）、模型（.pt）、曲线图（.png）。
"""
import gymnasium
import gymnasium as gym
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import random
import torch
from torch import nn
import yaml
from experience_replay import ReplayMemory
from dqn import DQN
from datetime import datetime, timedelta
import argparse
import itertools
import flappy_bird_gymnasium
import os

# 时间格式（用于日志）
DATE_FORMAT = "%m-%d %H:%M:%S"
# 训练输出目录（日志/模型/曲线图）
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)
# 使用无窗口后端，便于服务器/CI 环境保存图片
matplotlib.use("Agg")
# 自动选择计算设备（GPU 优先，其次 CPU）
device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"  # 强制使用 CPU（如需使用 GPU，可删除此行）

class Agent:
    def __init__(self, hyperparameters_set):
        with open('hyperparameters.yml', 'r') as file:
            all_hyperparameters = yaml.safe_load(file)
            hyperparameters = all_hyperparameters[hyperparameters_set]
            # print(hyperparameters)
        # 超参数（来自 `hyperparameters.yml`）
        self.env_id             = hyperparameters["env_id"]                    # 环境 ID（Gymnasium 注册名）
        self.learning_rate_a    = hyperparameters["learning_rate_a"]           # 学习率
        self.discount_factor_g  = hyperparameters["discount_factor_g"]         # 折扣因子 \( \gamma \)
        self.network_sync_rate  = hyperparameters["network_sync_rate"]         # 目标网络同步步数间隔
        self.replay_memory_size = hyperparameters["replay_memory_size"]        # 经验回放容量
        self.mini_batch_size    = hyperparameters["mini_batch_size"]           # 小批量大小
        self.epsilon_init       = hyperparameters["epsilon_init"]              # \(\epsilon\)-greedy 初始探索率
        self.epsilon_decay      = hyperparameters["epsilon_decay"]             # 探索率衰减系数
        self.epsilon_min        = hyperparameters["epsilon_min"]               # 探索率下限
        self.stop_on_reward     = hyperparameters["stop_on_reward"]            # 单局奖励达到该值可提前结束
        self.fc1_nodes          = hyperparameters["fc1_nodes"]                 # 隐藏层宽度
        self.env_make_params    = hyperparameters.get("env_make_params", {})   # env.make 额外参数（可选）
        self.enable_double_dqn  = hyperparameters["enable_double_dqn"]         # 是否启用 Double DQN 目标值
        self.enable_dueling_dqn = hyperparameters["enable_dueling_dqn"]        # 是否启用 Dueling 网络结构

        # 损失函数与优化器
        self.loss_fn = torch.nn.MSELoss()
        self.optimizer = None

        # 训练输出文件（写入 `runs/`）
        self.LOG_FILE   = os.path.join(RUNS_DIR, f"{hyperparameters_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{hyperparameters_set}.pt")
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f"{hyperparameters_set}.png")
    def run(self, is_training=True, render=False):
        """
        运行智能体
        Args:
            is_training: 是否训练模式
            render: 是否渲染游戏画面
        """
        if is_training:
            start_time = datetime.now()
            last_graph_update_time = start_time

            log_message = f"{start_time.strftime(DATE_FORMAT)} - Start training..."
            print(log_message)
            with open(self.LOG_FILE, "w") as file:
                file.write(log_message + "\n")
                
        render_mode = "human" if render else None
        env = gymnasium.make(self.env_id, render_mode=render_mode, **self.env_make_params)

        # 状态/动作空间维度
        num_states = env.observation_space.shape[0]  
        num_actions = env.action_space.n             

        # 每回合总奖励（用于画图/挑选最佳模型）
        rewards_per_episode = []

        # 策略网络（Policy Network）
        policy_dqn = DQN(num_states, num_actions, self.fc1_nodes, enable_dueling_dqn=self.enable_dueling_dqn).to(device)

        if is_training:
            # \(\epsilon\)-greedy 探索率
            epsilon = self.epsilon_init
            # 经验回放缓冲区
            memory = ReplayMemory(self.replay_memory_size)
            # 目标网络（Target Network）
            target_dqn = DQN(num_states, num_actions, self.fc1_nodes, enable_dueling_dqn=self.enable_dueling_dqn).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            # 优化器
            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)
            # 探索率历史（用于画图）
            epsilon_history = []
            # 步数计数器（用于控制目标网络同步）
            step_count = 0
            # 当前最佳回合奖励（用于保存最优模型）
            best_reward = -9999999
        else:
            # 测试模式下：加载已训练模型并切换到评估模式
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()

        for episode in itertools.count():
            # 重置环境
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            terminated = False
            episode_reward = 0.0

            # Gymnasium 中：
            # - terminated：任务完成/失败（真正终止）
            # - truncated：超时/被环境截断（这里未单独处理，按 terminated 流程记录）
            while not terminated and episode_reward < self.stop_on_reward:
                
                if is_training and random.random() < epsilon:
                    # 探索：随机动作
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    # 利用：贪心动作
                    with torch.no_grad():
                        # 增加 batch 维度后前向，再取 argmax 动作
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                # 与环境交互
                new_state, reward, terminated,truncated, info = env.step(action.item())
                
                # 累计回合奖励
                episode_reward += reward

                # 转为张量
                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                
                # 训练模式：存储转移（s, a, s', r, done）
                if is_training:
                    memory.append((state, action, new_state, reward, terminated))

                    # 训练步计数（用于同步目标网络）
                    step_count += 1

                # 状态推进
                state = new_state
            
            rewards_per_episode.append(episode_reward)

            if is_training:
                if episode_reward > best_reward:
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}:New best reward: {episode_reward:0.1f} at episode {episode},saving model..."
                    print(log_message)
                    with open(self.LOG_FILE, "a") as file:
                        file.write(log_message + "\n")
                    
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

                current_time = datetime.now()
                if current_time - last_graph_update_time > timedelta(seconds=10):
                    self.save_graph(rewards_per_episode, epsilon_history)
                    last_graph_update_time = current_time

                if len(memory) > self.mini_batch_size:
                    # 从回放缓冲区采样并更新网络
                    mini_batch = memory.sample(self.mini_batch_size)   
                    self.optimize(mini_batch, policy_dqn, target_dqn)
                    # 衰减探索率并记录
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                    epsilon_history.append(epsilon)
                    if step_count > self.network_sync_rate:
                        # 同步目标网络参数
                        target_dqn.load_state_dict(policy_dqn.state_dict())
                        step_count = 0

    def save_graph(self, rewards_per_episode, epsilon_history): 
        """保存训练曲线（平均奖励与 epsilon 衰减）。"""
        fig = plt.figure(1)

        # 近 100 回合平均奖励
        mean_rewards = np.zeros(len(rewards_per_episode))
        for x in range(len(rewards_per_episode)):
            mean_rewards[x] = np.mean(rewards_per_episode[max(0, x-99):(x+1)])
        plt.subplot(121)
        plt.xlabel("Episode")
        plt.ylabel("Mean Reward")
        plt.plot(mean_rewards)

        # epsilon 衰减曲线
        plt.subplot(122)
        plt.xlabel("Time Steps")
        plt.ylabel("Epsilon Decay")
        plt.plot(epsilon_history)

        # 保存图片
        plt.subplots_adjust(wspace=1.0, hspace=1.0)
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        """用一个 mini-batch 执行一次梯度更新。"""
        # mini-batch 转为张量
        states, actions, next_states, rewards, terminations = zip(*mini_batch)
        states = torch.stack(states)
        actions = torch.stack(actions)
        new_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)
        with torch.no_grad():
            if self.enable_double_dqn:
                # Double DQN：
                # - 用 policy 网络选 \(a^*=\arg\max_a Q_{policy}(s',a)\)
                # - 用 target 网络评估 \(Q_{target}(s',a^*)\)
                best_actions_from_policy = policy_dqn(new_states).argmax(dim=1)
                target_q = rewards + (1-terminations)*self.discount_factor_g* \
                            target_dqn(new_states).gather(dim=1, index=best_actions_from_policy.unsqueeze(dim=1)).squeeze()
            else:
                # 标准 DQN：直接取 target 网络的 max
                target_q = rewards + (1-terminations)*self.discount_factor_g*target_dqn(new_states).max(dim=1)[0]
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()
        # 最小化 TD 误差
        loss = self.loss_fn(current_q,target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train or test model')
    parser.add_argument('hyperparameters',help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    agent = Agent(hyperparameters_set=args.hyperparameters)

    if args.train:
        agent.run(is_training=True)
    else:
        agent.run(is_training=False, render=True)