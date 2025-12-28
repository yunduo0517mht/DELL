import re

# 原始长句
long_sentence = "电鳗2米长的身体里有许多专门发电的细胞，能产生600伏电击，足以电倒一个人。最新研究发现：它还能把猎物从藏身之处电出来，甚至能靠放电追踪猎物。"

# 正则表达式分割句子，包括更多的标点符号
sentences = re.split(r'[。！？；，]', long_sentence)

# 输出拆分后的句子
for sentence in sentences:
    if sentence.strip():  # 去除空行
        print(sentence.strip())