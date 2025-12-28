import torch
import torch.nn as nn
import shap_example
import numpy as np

# 假设有一个简单的图神经网络模型
class GNNModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(GNNModel, self).__init__()
        # 假设 GNN 之后连接一个线性层以实现 0-1 分类
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))  # 0到1之间的输出
        return x

# 假设这段代码是准备输入数据
# X_embedded: embedding后张量，意图特征和外部知识特征
# 例如，X_embedded可以是 (num_samples, embedding_size + intent_features + external_knowledge_features)
# y: 目标标签
X_embedded = torch.randn(100, 20)  # 示例数据，应根据实际情况替换
y = torch.randint(0, 2, (100,)).float()  # 二元分类标签

# 3. 实例化和训练模型
model = GNNModel(input_dim=X_embedded.size(1), output_dim=1)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 训练模型 (这里简化示例，实际代码中需进行多轮训练)
model.train()
for epoch in range(10):  # 假设我们训练10个epoch
    optimizer.zero_grad()
    outputs = model(X_embedded).squeeze()  # 预测输出
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

# 4. 使用SHAP的GradientExplainer来解释模型
model.eval()

# 示例数据用于SHAP
sample_data = X_embedded[:10]  # 随机选择10个数据点进行解释

# 由于SHAP库的Gradient Explainer的输入需要是numpy数组
sample_data_np = sample_data.detach().numpy()

explainer = shap.GradientExplainer(model, sample_data_np)
shap_values = explainer.shap_values(sample_data_np)

# 5. 可视化SHAP值
shap.initjs()
shap.summary_plot(shap_values, sample_data_np)

# 或者，对于特定样本，使用 bar plot
shap.force_plot(explainer.expected_value, shap_values[0], sample_data_np[0])