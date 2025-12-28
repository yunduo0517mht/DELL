import jieba
from gensim import corpora
from gensim.models import LdaModel
from collections import defaultdict

from openai import OpenAI

# 原始长句
long_sentence ="能电鱼，更能电力找鱼：别以为电鳗只有把鱼电晕一招！】电鳗2米长的身体里有许多专门发电的细胞，能产生600伏电击，足以电倒一个人。以为电鳗就这么点本事？最新研究发现：它还能把猎物从藏身之处电出来，甚至能靠放电追踪猎物。http:\/\/t.cn\/runzfkg但像超凡蜘蛛侠那样电出超能力是不行的[微笑]"
content=long_sentence+"拆分成短句"
# 将长句拆分为短句
molde = OpenAI(
        # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
        api_key="sk-fea22c819b7b4be69fb3b821a7e804e6",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
completion = molde.chat.completions.create(
        model="qwen2-72b-instruct",  # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        messages=[
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': content}
        ]
    )
text=completion.choices[0].message.content
sentences = [sentence.strip() for sentence in text.split('\n') if sentence.strip()]
print(sentences)
# 分词并去停用词
stop_words = set()  # 可以自定义中文停用词列表
processed_docs = [
    [word for word in jieba.cut(sentence) if word not in stop_words]
    for sentence in sentences
]

# 创建字典和语料库
dictionary = corpora.Dictionary(processed_docs)
corpus = [dictionary.doc2bow(doc) for doc in processed_docs]

# 训练 LDA 模型，选择主题数量
num_topics = 3  # 根据需求选择主题数量
lda_model = LdaModel(corpus, num_topics=num_topics, id2word=dictionary, passes=10)

# 输出主题关键字
for idx, topic in lda_model.print_topics(-1):
    print(f"主题 {idx}: {topic}")

# 按主题分类短句
topic_dict = defaultdict(list)

for i, doc in enumerate(corpus):
    # 获取主题分布
    topic_distribution = lda_model.get_document_topics(doc)

    # 选择主题分数最高的主题
    dominant_topic = max(topic_distribution, key=lambda x: x[1])[0]

    # 分类短句
    topic_dict[dominant_topic].append(sentences[i])

# 输出分类结果
for topic, grouped_sentences in topic_dict.items():
    print(f"\n主题 {topic}:")
    for sentence in grouped_sentences:
        print(f" - {sentence}")