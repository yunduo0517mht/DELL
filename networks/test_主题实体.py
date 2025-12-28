import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import gym
import numpy as np
from collections import deque
import random

# 定义 GAT 网络
class GAT(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, heads=2):
        super(GAT, self).__init__()
        self.gat1 = GATConv(input_dim, hidden_dim, heads=heads)
        self.gat2 = GATConv(hidden_dim * heads, output_dim, heads=1)

    def forward(self, x, edge_index):
        x = F.relu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return x

# 定义 Actor-Critic 网络
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(ActorCritic, self).__init__()
        self.gat = GAT(state_dim, hidden_dim, hidden_dim)
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index):
        x = self.gat(x, edge_index)
        action_probs = F.softmax(self.actor(x), dim=-1)
        state_value = self.critic(x)
        return action_probs, state_value

# PPO 算法
class PPO:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, clip_epsilon=0.2):
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon

    def update(self, states, actions, rewards, next_states, dones, edge_index):
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)

        # 计算优势函数
        with torch.no_grad():
            _, next_values = self.policy(next_states, edge_index)
            targets = rewards + (1 - dones) * self.gamma * next_values
            _, values = self.policy(states, edge_index)
            advantages = targets - values

        # 计算策略损失
        action_probs, values = self.policy(states, edge_index)
        dist = torch.distributions.Categorical(action_probs)
        old_log_probs = dist.log_prob(actions)

        # 计算新的策略损失
        new_dist = torch.distributions.Categorical(action_probs)
        new_log_probs = new_dist.log_prob(actions)
        ratio = (new_log_probs - old_log_probs).exp()

        # PPO 裁剪
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # 价值函数损失
        value_loss = F.mse_loss(values, targets)

        # 总损失
        loss = policy_loss + value_loss

        # 更新网络
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

# 训练环境
def train():
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # 假设图的边索引（这里简化处理）
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long).t().contiguous()

    ppo = PPO(state_dim, action_dim)
    episodes = 1000
    max_steps = 200
    batch_size = 32

    for episode in range(episodes):
        state = env.reset()
        states, actions, rewards, next_states, dones = [], [], [], [], []

        for step in range(max_steps):
            # 将状态转换为图节点特征
            x = torch.FloatTensor(state).unsqueeze(0)
            action_probs, _ = ppo.policy(x, edge_index)
            action = torch.multinomial(action_probs, 1).item()

            next_state, reward, done, _ = env.step(action)

            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)

            state = next_state

            if done:
                break

        # 更新 PPO
        ppo.update(states, actions, rewards, next_states, dones, edge_index)

        if episode % 10 == 0:
            print(f"Episode {episode}, Reward: {sum(rewards)}")

if __name__ == "__main__":
    train()