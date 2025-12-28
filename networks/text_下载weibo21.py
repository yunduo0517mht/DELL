import json
from datasets import load_dataset

# 加载Weibo21数据集
weibo21_dataset = load_dataset("FinanceMTEB/MDFEND-Weibo21")

print(len(weibo21_dataset))
# 提取训练集的数据
train_data = weibo21_dataset['test']

# 重构数据格式，保留'sentence'和'label'
formatted_data = [[item['sentence'], item['label']] for item in train_data]

# 将结果保存为JSON文件
with open('../data/datasets/TASK1/weibo212.json', 'w', encoding='utf-8') as f:
    json.dump(formatted_data, f, ensure_ascii=False)

print("数据集已保存为符合指定格式的JSON文件。")