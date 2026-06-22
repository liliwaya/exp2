import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import BertModel, BertTokenizer
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# 读取CSV文件
input_file = 'train_set_raw.csv'
df = pd.read_csv(input_file)

# 按8:2比例分割数据
train_df, test_df = train_test_split(df, test_size=0.2, random_state=0)

# 保存分割后的文件
train_df.to_csv('train_set.csv', index=False)
test_df.to_csv('test_set.csv', index=False)

print(f"原始数据大小: {df.shape}")
print(f"训练集大小: {train_df.shape} ({len(train_df)} 行)")
print(f"测试集大小: {test_df.shape} ({len(test_df)} 行)")
print(f"分割比例: {len(train_df)/len(df):.1%} : {len(test_df)/len(df):.1%}")
