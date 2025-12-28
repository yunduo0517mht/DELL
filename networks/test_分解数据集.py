import pandas as pd
import json

# 读取 Excel 文件
df = pd.read_excel('D:\桌面\work\code\DELL-main(主题一版） - 副本\data\datasets\TASK1\Constraint_Train.xlsx')

# 创建数据结构
result = []
for index, row in df.iterrows():
    # 使用 iloc 访问列
    news_content = row.iloc[1]  # 第二列是新闻内容
    label = row.iloc[2]  # 第三列是标签
    if label == 'real':
        label_value = 1
    elif label == 'fake':
        label_value = 0
    else:
        continue  # 如果标签不是 real 或 fake，跳过该行

    result.append([news_content, label_value])

# 将结果写入 JSON 文件，使用 utf-8 编码
with open('../data/datasets/TASK1/covid19.json', 'w', encoding='utf-8') as json_file:
    json.dump(result, json_file, ensure_ascii=False, indent=4)

print("JSON 文件已生成。")