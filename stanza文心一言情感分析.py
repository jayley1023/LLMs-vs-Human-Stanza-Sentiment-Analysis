import os
import stanza
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import csv

# Download and load the Chinese model for Stanza
stanza.download('zh')
nlp = stanza.Pipeline(lang='zh', processors='tokenize,sentiment')

# 读取文件中的文本内容
def read_text_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()
    return text

# 指定机器生成文本和人类写作文本文件的路径
machine_generated_text_file_path = '/'
human_written_text_file_path = '/'

# 从文件中读取文本内容
machine_generated_texts = [read_text_file(machine_generated_text_file_path)]
human_generated_texts = [read_text_file(human_written_text_file_path)]

# Define sentiment analysis
def analyze_sentiments(texts):
    results = []
    for text in texts:
        doc = nlp(text)
        for sentence in doc.sentences:
            sentiment = sentence.sentiment
            if sentiment == 0:
                label = 'Negative'
            elif sentiment == 1:
                label = 'Neutral'
            elif sentiment == 2:
                label = 'Positive'
            results.append({'sentence': sentence.text, 'label': label})
    return results

# Analyze sentiments
machine_sentiments = analyze_sentiments(machine_generated_texts)
human_sentiments = analyze_sentiments(human_generated_texts)

# Convert sentiments to numerical values for plotting
sentiment_map = {'Negative': -1, 'Neutral': 0, 'Positive': 1}

def convert_sentiments(sentiments):
    return [{'sentence': item['sentence'], 'sentiment_score': sentiment_map[item['label']], 'label': item['label']} for item in sentiments]

machine_sentiments = convert_sentiments(machine_sentiments)
human_sentiments = convert_sentiments(human_sentiments)

# Save results to CSV
with open('machine_generated_sentiments.csv', 'w', newline='') as csvfile:
    fieldnames = ['sentence', 'sentiment_score', 'label']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(machine_sentiments)

with open('human_generated_sentiments.csv', 'w', newline='') as csvfile:
    fieldnames = ['sentence', 'sentiment_score', 'label']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(human_sentiments)

# Load CSV files into DataFrames
df_machine = pd.read_csv('machine_generated_sentiments.csv')
df_human = pd.read_csv('human_generated_sentiments.csv')

# Add a column to identify source
df_machine['Type'] = 'Machine Generated'
df_human['Type'] = 'Human Generated'

# Combine DataFrames
df_combined = pd.concat([df_machine, df_human])

# Rename columns for consistency
df_combined.rename(columns={'sentiment_score': 'Sentiment'}, inplace=True)

# 统计每种情感的频率和占比
def calculate_sentiment_statistics(df, text_type):
    sentiment_counts = df['label'].value_counts()
    total = len(df)
    stats = {}
    for sentiment in ['Negative', 'Neutral', 'Positive']:
        count = sentiment_counts.get(sentiment, 0)
        percentage = (count / total) * 100
        stats[sentiment] = {'count': count, 'percentage': percentage}
    return pd.DataFrame.from_dict(stats, orient='index', columns=['count', 'percentage']).reset_index().rename(columns={'index': 'Sentiment'}).assign(Type=text_type)

machine_stats = calculate_sentiment_statistics(df_machine, 'Machine Generated')
human_stats = calculate_sentiment_statistics(df_human, 'Human Generated')

# Combine statistics into a single DataFrame for easy comparison
df_stats_combined = pd.concat([machine_stats, human_stats])

print("Sentiment Statistics:")
print(df_stats_combined)

# Plot density plot
plt.figure(figsize=(12, 8))
sns.kdeplot(data=df_combined, x='Sentiment', hue='Type', fill=True, common_norm=False, palette={'Human Generated': 'orange','Machine Generated': 'blue'})
plt.title('Kimi Sentiment Distribution Density Plot')
plt.xlabel('Sentiment Score')
plt.ylabel('Density')

# Add custom legend
plt.legend(title='Text Source', loc='upper right', labels=['Human Generated','Machine Generated'])

plt.grid(True)
plt.show()
