from openai import OpenAI

molde = OpenAI(
        # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
        api_key="sk-fea22c819b7b4be69fb3b821a7e804e6",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
prompt="能电鱼，更能电力找鱼：别以为电鳗只有把鱼电晕一招！】电鳗2米长的身体里有许多专门发电的细胞，能产生600伏电击，足以电倒一个人。以为电鳗就这么点本事？最新研究发现：它还能把猎物从藏身之处电出来，甚至能靠放电追踪猎物。http:\/\/t.cn\/runzfkg但像超凡蜘蛛侠那样电出超能力是不行的[微笑].这个新闻,哪些部分需要求证?\n"+"1、电鳗的生理特征：电鳗2米长的身体里有许多专门发电的细胞? 2、电压和电击能力：能产生600伏电击? 3、电鳗的猎物捕捉能力：它还能把猎物从藏身之处电出来? 4、放电追踪猎物：能靠放电追踪猎物?\n"
question="这个新闻,哪些部分需要求证?"
new="【广寒宫不再是传说啦[兔子]】国际天文学联合会宣布，中国嫦娥三号探测器落在月亮上后，玉兔月球车又出去跑了一圈的那块地，被正式命名为广寒宫。附近三个撞击坑分别命名为紫微、天市、太微。现在，嫦娥和玉兔仍住在广寒宫中。\n"
content=prompt+new+question
print(content)
completion = molde.chat.completions.create(
        model="qwen2-72b-instruct",  # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        messages=[
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': content}
        ]
    )
print(completion.choices[0].message.content)