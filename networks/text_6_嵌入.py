import torch
from openai import OpenAI

client = OpenAI(
            api_key="sk-fea22c819b7b4be69fb3b821a7e804e6",  # 如果您没有配置环境变量，请在此处用您的API Key进行替换
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  # 百炼服务的base_url
        )
response = client.embeddings.create(
            model="text-embedding-v3",
            input="衣服的质量杠杠的，很漂亮，不枉我等了这么久啊，喜欢，以后还来这里买",
            dimensions=1024,
            encoding_format="float"
            )

print(response.model_dump_json())
embedding_vector = response.data[0].embedding  # 假设结构
tensor = torch.tensor(embedding_vector, dtype=torch.float32)
tensor = tensor.unsqueeze(0)

print(tensor)
print(tensor.shape)