import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from torch_sparse.testing import tensor


class CustomGATConv(GATConv):
    def __init__(self, in_channels, out_channels, heads=1, **kwargs):
        super(CustomGATConv, self).__init__(in_channels, out_channels, heads, **kwargs)

    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=None):
        # 调用父类的 forward 方法，计算输出和注意力系数
        out, attention_weights = super().forward(
            x, edge_index,
            edge_attr=edge_attr,
            return_attention_weights=True
        )
        source_nodes = [1, 2, 3]
        source_nodes_tensor=torch.tensor(source_nodes)
        target_node = 0
        # 修改前3个节点的注意力系数
        # 假设修改逻辑是将前三个节点的注意力系数乘以一个固定的倍数，例如2
        indices = torch.where((edge_index[0].unsqueeze(1) == source_nodes_tensor).any(dim=1) & (edge_index[1] == target_node))[0]

        # 修改对应的注意力权重
        for index in indices:
            attention_weights[index] *= 2

            # 输出修改后的注意力权重
        print("Modified Attention Weights:")
        print(attention_weights)

        return out, attention_weights  # 返回输出和更新后的注意力系数

# 创建一个简单的图数据集
def create_graph_data():
    # 定义节点特征
    x = torch.tensor([[0.5, 0.2],  # 节点 0
                      [0.3, 0.4],  # 节点 1
                      [0.1, 0.2],  # 节点 2
                      [0.8, 0.6],  # 节点 3
                      [0.7, 0.9]], dtype=torch.float)  # 节点 4

    # 定义边连接
    edge_index = torch.tensor([[0, 0, 1, 2, 3],  # 源节点
                                [1, 2, 2, 3, 4]], dtype=torch.long)  # 目标节点

    return Data(x=x, edge_index=edge_index)

# 初始化图数据
data = create_graph_data()

# 使用自定义的 GATConv 进行前向传播
custom_gat_conv = CustomGATConv(in_channels=2, out_channels=2, heads=1)
custom_gat_conv.train()  # 确保处于训练模式

# 执行前向传播，获取输出和注意力系数
output, attention_weights = custom_gat_conv(data.x, data.edge_index, return_attention_weights=True)

# 输出结果
print("Output from Custom GATConv:")
print(output)
print("Attention Weights (modified):")
print(attention_weights)