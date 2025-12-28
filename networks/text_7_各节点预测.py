
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GATConv

# 1. 准备数据
# 示例数据设置
# 假设我们有 6 个节点，每个节点有 3 维特征，节点 0 到 2 为“真”，3 到 5 为“假”
features = torch.tensor([[1.0, 0.0, 1.0],
                         [1.0, 1.0, 0.0],
                         [1.0, 1.0, 1.0],
                         [0.0, 0.0, 1.0],
                         [0.0, 1.0, 0.0],
                         [0.0, 0.0, 0.0]], dtype=torch.float)

# 指定边，形成图结构
edge_index = torch.tensor([[0, 1, 0, 2, 1, 2, 3, 4, 4, 5],
                           [1, 0, 2, 0, 2, 1, 4, 3, 5, 4]], dtype=torch.long)

# 标签：0 表示 “真”，1 表示 “假”
labels = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)

# 创建图数据对象
data = Data(x=features, edge_index=edge_index, y=labels)

# 2. 定义 GAT 模型
class GATClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=1):
        super(GATClassifier, self).__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=heads)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

# 3. 训练模型
def train(model, data, optimizer, epochs=200):
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out[data.y != -1], data.y[data.y != -1])  # 忽略未标记的节点
        loss.backward()
        optimizer.step()

# 4. 获取节点的预测结果
def evaluate(model, data):
    model.eval()
    with torch.no_grad():
        out = model(data)
        preds = out.argmax(dim=1)
    return preds

# 设置超参数和模型
in_dim = features.size(1)  # 输入特征维度
hidden_dim = 4             # 隐藏层维度
out_dim = 2                # 输出类别数
model = GATClassifier(in_dim, hidden_dim, out_dim, heads=1)

# 优化器
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 训练模型
train(model, data, optimizer, epochs=200)

# 评估模型
preds = evaluate(model, data)

# 5. 输出每个节点的预测结果
for node_idx, prediction in enumerate(preds):
    print(f"Node {node_idx}: {'True' if prediction == 0 else 'False'}")