import shap
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# 假设这是您的数据集
data = pd.DataFrame({
    'text_feature': ["央视曝光：投资85亿！贵阳30000套保障房竟闲置！"],
    'writing_intent_feature': [0.8],  # 示例值
    'spreading_intent_feature': [0.6],  # 示例值
    'comment_feature': [0.4]  # 示例值
})

# 标签
labels = [0]  # 该新闻被标记为假新

# 模型训练
model = RandomForestClassifier()
model.fit(data[['writing_intent_feature', 'spreading_intent_feature', 'comment_feature']], labels)

# 计算SHAP值
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(data[['writing_intent_feature', 'spreading_intent_feature', 'comment_feature']])

# 可视化SHAP值
shap.summary_plot(shap_values[1], data[['writing_intent_feature', 'spreading_intent_feature', 'comment_feature']])

# 单个样本的可视化
shap.initjs()
shap.force_plot(explainer.expected_value[1], shap_values[1], data[['writing_intent_feature', 'spreading_intent_feature', 'comment_feature']])