import torch

# 给定的边索引和注意力权重
edge_index = torch.tensor([[0, 0, 1, 2, 3, 0, 1, 2, 3, 4],
                            [1, 2, 2, 3, 4, 0, 1, 2, 3, 4]])
attention_weights = torch.tensor([[0.5069],
                                   [0.3663],
                                   [0.3201],
                                   [0.4807],
                                   [0.5043],
                                   [1.0000],
                                   [0.4931],
                                   [0.3136],
                                   [0.5193],
                                   [0.4957]])

# 找到源节点为 1，目标节点为 0 的边的索引
# edge_index[0] 表示源节点，edge_index[1] 表示目标节点
source_node = 3
target_node = 4

# 查找索引
# 使用 torch.where 函数来找到满足条件的索引
indices = torch.where((edge_index[0] == source_node) & (edge_index[1] == target_node))[0]

# 修改对应的注意力权重
for index in indices:
    attention_weights[index] *= 2

# 输出修改后的注意力权重
print("Modified Attention Weights:")
print(attention_weights)