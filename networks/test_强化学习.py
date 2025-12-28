import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import gym
import numpy as np
from collections import deque
import random

# 定义GAT网络
class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=1):
        super(GAT, self).__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x

# 定义Actor-Critic网络
class ActorCritic(nn.Module):
    def __init__(self, gat, action_dim):
        super(ActorCritic, self).__init__()
        self.gat = gat
        self.actor = nn.Linear(gat.out_channels, action_dim)
        self.critic = nn.Linear(gat.out_channels, 1)

    def forward(self, x, edge_index):
        gat_output = self.gat(x, edge_index)
        action_probs = F.softmax(self.actor(gat_output), dim=-1)
        state_value = self.critic(gat_output)
        return action_probs, state_value

# PPO算法
class PPO:
    def __init__(self, actor_critic, lr=3e-4, gamma=0.99, clip_epsilon=0.2):
        self.actor_critic = actor_critic
        self.optimizer = torch.optim.Adam(actor_critic.parameters(), lr=lr)
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon

    def update(self, batch):
        states, edge_indices, actions, old_probs, rewards, dones = batch

        # 计算新的动作概率和状态值
        new_probs, state_values = self.actor_critic(states, edge_indices)
        new_probs = new_probs.gather(1, actions.unsqueeze(1))

        # 计算优势函数
        advantages = rewards - state_values.detach()

        # 计算PPO损失
        ratio = new_probs / old_probs
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()

        # 计算Critic损失
        critic_loss = F.mse_loss(state_values, rewards)

        # 总损失
        loss = actor_loss + 0.5 * critic_loss

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

# 示例环境（假设为图结构环境）
class GraphEnv(gym.Env):
    def __init__(self):
        self.nodes = 5
        self.edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)
        self.node_features = torch.randn(self.nodes, 10)  # 10维特征
        self.action_space = gym.spaces.Discrete(2)  # 假设动作空间为2

    def reset(self):
        return self.node_features

    def step(self, action):
        reward = random.random()
        done = random.random() < 0.1
        return self.node_features, reward, done, {}

# 训练循环
def train():
    env = GraphEnv()
    gat = GAT(in_channels=10, hidden_channels=16, out_channels=8, heads=2)
    actor_critic = ActorCritic(gat, env.action_space.n)
    ppo = PPO(actor_critic)

    episodes = 1000
    batch_size = 32
    replay_buffer = deque(maxlen=1000)

    for episode in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0

        while not done:
            # 使用GAT提取特征
            action_probs, _ = actor_critic(state, env.edge_index)
            action = torch.multinomial(action_probs, 1).item()

            # 与环境交互
            next_state, reward, done, _ = env.step(action)
            total_reward += reward

            # 存储经验
            replay_buffer.append((state, env.edge_index, action, action_probs[action], reward, done))

            state = next_state

            # 更新模型
            if len(replay_buffer) >= batch_size:
                batch = random.sample(replay_buffer, batch_size)
                states, edge_indices, actions, old_probs, rewards, dones = zip(*batch)
                states = torch.stack(states)
                edge_indices = torch.stack(edge_indices)
                actions = torch.tensor(actions)
                old_probs = torch.tensor(old_probs)
                rewards = torch.tensor(rewards, dtype=torch.float32)
                dones = torch.tensor(dones, dtype=torch.float32)

                loss = ppo.update((states, edge_indices, actions, old_probs, rewards, dones))
                print(f"Episode {episode}, Loss: {loss:.4f}, Reward: {total_reward:.2f}")

if __name__ == "__main__":
    train()