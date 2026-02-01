"""
强化学习智能体实现 - 使用DQN算法控制游戏

# 训练模式
python agent.py CartPole1 --train
python agent.py flappybird1 --train
# 或者测试模式（渲染）
python agent.py CartPole1
python agent.py flappybird1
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

# 时间格式
DATE_FORMAT = "%m-%d %H:%M:%S"
# 运行目录
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)
# 创建matplotlib
matplotlib.use("Agg")
# 自动检测设备（GPU或CPU）
device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"  #强制使用CPU

class Agent:
    def __init__(self, hyperparameters_set):
        with open('hyperparameters.yml', 'r') as file:
            all_hyperparameters = yaml.safe_load(file)
            hyperparameters = all_hyperparameters[hyperparameters_set]
            # print(hyperparameters)
        # 超参数
        self.env_id             = hyperparameters["env_id"]                    # 环境ID
        self.learning_rate_a    = hyperparameters["learning_rate_a"]           # 学习率
        self.discount_factor_g  = hyperparameters["discount_factor_g"]         # 折扣因子
        self.network_sync_rate  = hyperparameters["network_sync_rate"]         # 同步目标网络间隔
        self.replay_memory_size = hyperparameters["replay_memory_size"]        # 经验回放缓冲区大小
        self.mini_batch_size    = hyperparameters["mini_batch_size"]           # 批量大小
        self.epsilon_init       = hyperparameters["epsilon_init"]              # 随机动作概率初始值
        self.epsilon_decay      = hyperparameters["epsilon_decay"]             # 随机动作概率衰减
        self.epsilon_min        = hyperparameters["epsilon_min"]               # 随机动作概率最小值
        self.stop_on_reward     = hyperparameters["stop_on_reward"]            # 停止条件
        self.fc1_nodes          = hyperparameters["fc1_nodes"]                 # 全连接层节点数
        self.env_make_params    = hyperparameters.get("env_make_params", {})   # 环境参数，默认空字典
        self.enable_double_dqn  = hyperparameters["enable_double_dqn"]         # 是否使用双DQN
        # 损失函数和优化器
        self.loss_fn = torch.nn.MSELoss()
        self.optimizer = None
        # 日志文件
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

        # 获取状态和动作空间维度
        num_states = env.observation_space.shape[0]  
        num_actions = env.action_space.n             

        # 存储随机动作概率
        rewards_per_episode = []

        # 初始化DQN网络并移动到指定设备
        policy_dqn = DQN(num_states, num_actions, self.fc1_nodes).to(device)

        if is_training:
            # 随机动作概率
            epsilon = self.epsilon_init
            # 创建经验回放缓冲区
            memory = ReplayMemory(self.replay_memory_size)
            # 目标DQN网络
            target_dqn = DQN(num_states, num_actions, self.fc1_nodes).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            # 优化器
            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)
            # 随机动作概率历史
            epsilon_history = []
            # 步骤计数器
            step_count = 0
            # 最佳奖励
            best_reward = -9999999
        else:
            # 测试模式下，使用加载的模型
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            # 评估模式下，将模型设置为评估模式
            policy_dqn.eval()

        for episode in itertools.count():
            state, _ = env.reset()  # 重置环境
            state = torch.tensor(state, dtype=torch.float, device=device)

            terminated = False
            episode_reward = 0.0

            while not terminated and episode_reward < self.stop_on_reward:
                
                if is_training and random.random() < epsilon:
                    # 随机动作
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    # 贪心动作
                    with torch.no_grad():
                        # tensor([1,2,3,..]) ==> tensor([0,1,2,3,..])
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                # 执行动作并获取反馈
                new_state, reward, terminated,truncated, info = env.step(action.item())
                
                # 更新总奖励
                episode_reward += reward

                # 将状态转换序列转换为张量
                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                
                # 训练模式下，将状态转换序列存储到经验回放缓冲区中
                if is_training:
                    # 存储状态转换序列
                    memory.append((state, action, new_state, reward, terminated))

                    # 训练模式下，进行模型更新
                    step_count += 1

                # 训练模式下，从经验回放缓冲区中随机采样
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
                    # 从经验回放缓冲区中随机采样
                    mini_batch = memory.sample(self.mini_batch_size)   
                    # 模型更新=>
                    self.optimize(mini_batch, policy_dqn, target_dqn)
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                    epsilon_history.append(epsilon)
                    if step_count > self.network_sync_rate:
                        # 同步目标DQN网络参数
                        target_dqn.load_state_dict(policy_dqn.state_dict())
                        step_count = 0

    def save_graph(self, rewards_per_episode, epsilon_history): 
        # 绘制曲线
        fig = plt.figure(1)

        # 平均奖励
        mean_rewards = np.zeros(len(rewards_per_episode))
        for x in range(len(rewards_per_episode)):
            mean_rewards[x] = np.mean(rewards_per_episode[max(0, x-99):(x+1)])
        plt.subplot(121)
        plt.xlabel("Episode")
        plt.ylabel("Mean Reward")
        plt.plot(mean_rewards)

        # 随机动作概率
        plt.subplot(122)
        plt.xlabel("Time Steps")
        plt.ylabel("Epsilon Decay")
        plt.plot(epsilon_history)

        # 保存图片
        plt.subplots_adjust(wspace=1.0, hspace=1.0)
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # 将状态转换序列转换为张量
        states, actions, next_states, rewards, terminations = zip(*mini_batch)
        # 模型预测
        states = torch.stack(states)
        actions = torch.stack(actions)
        new_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)
        with torch.no_grad():
            if self.enable_double_dqn:
                best_actions_from_policy = policy_dqn(new_states).argmax(dim=1)
                target_q = rewards + (1-terminations)*self.discount_factor_g* \
                            target_dqn(new_states).gather(dim=1, index=best_actions_from_policy.unsqueeze(dim=1)).squeeze()
            else:
                target_q = rewards + (1-terminations)*self.discount_factor_g*target_dqn(new_states).max(dim=1)[0]
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()
        # 损失函数
        loss = self.loss_fn(current_q,target_q)
        # 优化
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