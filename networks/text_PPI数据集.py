from torch_geometric.datasets import PPI

# 加载 PPI 数据集
dataset = PPI(root='path/to/dataset')

# 查看数据集的基本信息
print(len(dataset))  # 图的数量
data = dataset[0]    # 访问第一个图

# 查看节点和边的特征
print(data.x)        # 节点特征
print(data.edge_index)  # 边的连接信息
print(data.y)        # 标签