import re

# 原始字符串
text = (
    '1. 电鳗的身体内有特殊发电细胞，长达2米。\n'  
    '2. 它能产生高达600伏的电击，足可电倒人。\n'  
    '3. 不仅如此，电鳗还有更多绝技。\n'  
    '4. 最新研究表明，电鳗能用电击迫使猎物现身。\n'  
    '5. 甚至，它能通过放电追踪猎物位置。\n'  
    '6. 想要像超凡蜘蛛侠那样获得超能力？不行哦，这只是电鳗的专属技能。'
)

# 按行分割字符串并移除空行
sentences = [sentence.strip() for sentence in text.split('\n') if sentence.strip()]

# 输出结果
for sentence in sentences:
    print(sentence)