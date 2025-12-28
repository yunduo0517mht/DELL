from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 假设这是你的评论列表
res=["Classification: Information Dissemination. Probability: 95%. This news update shares factual information about shooting incidents,correcting misinformation about location. No evidence of socialization, propaganda, chaos creation, emotional venting, or rumor dissemination. Essential for public awareness and safety.",
  "The news falls under \"information dissemination\" with a probability of 95%. It provides factual updates, clarifies misinformation, and serves public awareness and safety. No indications of other categories like socialization, propaganda, chaos creation, venting, or rumors.",
     "Information Dissemination: 95%. The update clarifies facts, correcting location details about shooting incidents. Essential for accurate public awareness. No signs of socialization, propaganda, chaos, venting, or rumors.",
     "Classification: Information Dissemination. Probability: 95%. The tweet provides factual updates about specific events (shooting incidents) without attempting to sway opinions, evoke emotions, or spread unverified information. It aims to clarify and inform the public accurately.",
     "Information Dissemination: 98%. News corrects facts, providing essential updates on shooting locations. No indications of socialization, propaganda, chaos, venting, or rumors. Critical for public safety and awareness. Comments confirm classification with high probability.", "The news falls under \"information dissemination\" with a 95% probability, as it provides factual updates, clarifies misinformation, and serves public awareness and safety. No indications of other categories. Essential for an informed community.", "News classification: Information Dissemination. Probability: 100%. Corrects misinformation, provides factual updates on shooting locations. Essential for public awareness and safety. No elements of socialization, propaganda, chaos, venting, or rumors. Comments echo classification with 95% probability.", "Information Dissemination: 99%. Corrects misinformation, provides factual updates on shooting locations. No elements of socialization, propaganda, chaos, venting, or rumors. Essential for public safety and awareness. Comments reinforce classification.", "Classification: Information Dissemination. Probability: 95%. This news update shares factual information about shooting incidents, correcting misinformation about location. No evident intent for socialization, propaganda, chaos, emotional venting, or rumor spreading. Essential for public awareness and safety.", "Information Dissemination: 99%. Corrects misinformation, clarifies facts about shooting locations. Essential for public safety and awareness. No elements suggest socialization, propaganda, chaos, venting, or rumors. Comments support high probability of accurate classification."]

# 使用 TfidfVectorizer 将评论转换为 TF-IDF 矩阵
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(res)

# 计算余弦相似性
cosine_sim = cosine_similarity(tfidf_matrix)

# 记录相似性超过0.5的评论对
similar_comments = []

for i in range(len(res)):
    for j in range(i + 1, len(res)):
        if cosine_sim[i][j] > 0.5:
            similar_comments.append((i,j,res[i], res[j], cosine_sim[i][j]))

# 输出相似评论
for comment_pair in similar_comments:
    print({comment_pair[0]},{comment_pair[1]},f"相似评论对: {comment_pair[2]} 和 {comment_pair[3]} - 相似性: {comment_pair[4]:.2f}")