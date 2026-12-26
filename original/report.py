import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create DataFrame from classification metrics
data = {
    'Category': ['benign', 'defacement', 'malware', 'phishing'],
    'Precision': [0.95, 0.99, 0.99, 0.89],
    'Recall': [0.98, 0.99, 0.95, 0.77],
    'F1-Score': [0.97, 0.99, 0.97, 0.83]
}

df = pd.DataFrame(data)

# Melt the DataFrame for easier plotting
df_melted = pd.melt(df, id_vars=['Category'], 
                    var_name='Metric', 
                    value_name='Score')

# Create the visualization
plt.figure(figsize=(12, 6))
sns.barplot(x='Category', y='Score', hue='Metric', data=df_melted)

# Customize the plot
plt.title('Classification Metrics by Category', fontsize=14, pad=20)
plt.xlabel('URL Category', fontsize=12)
plt.ylabel('Score', fontsize=12)

# Rotate x-axis labels for better readability
plt.xticks(rotation=0)

# Add value labels on the bars
for container in plt.gca().containers:
    plt.gca().bar_label(container, fmt='%.2f', padding=3)

# Adjust layout to prevent label cutoff
plt.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()

# Show the plot
plt.show()