import pickle
import json
import pandas as pd
import numpy as np

# 读取 pkl 文件
pkl_file_path = 'D:\桌面\work\code\DELL-main(主题一版） - 副本\data/train.pkl'

with open(pkl_file_path, 'rb') as file:
    data = pickle.load(file)

# 检查数据类型并进行相应的转换
if isinstance(data, pd.DataFrame):
    # 将 DataFrame 转换为字典格式
    data = data.to_dict(orient='records')  # 转换为字典列表
elif isinstance(data, np.ndarray):
    # 如果是 ndarray，转换为列表
    data = data.tolist()

# 转换为 JSON 文件
json_file_path = '输出文件路径.json'
with open(json_file_path, 'w', encoding='utf-8') as json_file:
    json.dump(data, json_file, ensure_ascii=False, indent=4)

print("JSON 文件已生成，保存在:", json_file_path)