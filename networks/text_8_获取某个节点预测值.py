import torch
import torch.nn as nn
import torch.nn.functional as F

class FakeNewsDetector(nn.Module):
    def __init__(self, num_nodes, node_feature_dim, num_classes):
        super(FakeNewsDetector, self).__init__()
        # 定义一个线性层，用于节点的分类
        self.node_cls = nn.Linear(node_feature_dim, num_classes)

    def forward(self, reps):
        # 假设 reps 的形状是 (batch_size, num_nodes, node_feature_dim)
        # 计算每个节点的预测值
        node_predictions = self.node_cls(reps)  # 输出形状 (batch_size, num_nodes, num_classes)

        return node_predictions

# 参数设置
num_nodes = 7         # 节点数量
node_feature_dim = 1024  # 每个节点特征维度
num_classes = 2       # 二分类（真的/假的）

# 创建模型
model = FakeNewsDetector(num_nodes, node_feature_dim, num_classes)

# 模拟输入：一个图的所有节点特征，假设只有一个批次（batch_size=1）
reps = torch.randn(1, num_nodes, node_feature_dim)  # 形状为 (1, 7, 1024)

# 前向传播，获取所有节点的预测值
node_predictions = model(reps)  # 输出形状 (1, 7, 2)

# 获取第二到第四个节点的预测值（注意：索引从0开始）
specific_node_predictions = node_predictions[0, 1:4]  # 提取第2到第4个节点的预测

# 打印结果
print("预测值（第二到第四个节点）:")
print(specific_node_predictions)

# 如果需要，可以将预测值转化为概率
probabilities = F.softmax(specific_node_predictions, dim=-1)  # 计算每个节点的类别概率
print("\n预测概率（第二到第四个节点）:")
print(probabilities)