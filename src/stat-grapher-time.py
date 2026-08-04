import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_context("paper")

# Read CSV data
df = pd.read_csv("stats.csv")

# Filter for Training Time data
time_df = df[df['Metric'] == 'Training_Time'].copy()

# Create a combined label for x-axis
time_df['Algorithm_Target'] = time_df['Algorithm'] + ' - ' + time_df['Target']

# Sort values by mean time
time_df = time_df.sort_values('Mean')

# Create plot
plt.figure(figsize=(14, 8))
ax = sns.barplot(
    data=time_df,
    x='Algorithm_Target',
    y='Mean',
    # palette='mako',
    palette='tab10',
    hue='Algorithm',
    alpha=.8,
    legend=False,
    order=time_df['Algorithm_Target']
)

# Add error bars
ax.errorbar(
    x=time_df['Algorithm_Target'],
    y=time_df['Mean'],
    yerr=time_df['Std'],
    fmt='none',
    ecolor='black',
    capsize=5,
    label='Desv. Est.'
)

# Add data labels
for i, p in enumerate(ax.patches):
    ax.annotate(
        f"{time_df['Mean'].iloc[i]:.2f} ± {time_df['Std'].iloc[i]:.2f} s",
        (p.get_x() + p.get_width() / 2., p.get_height()),
        ha='center',
        va='center',
        fontsize=9,
        color='black',
        xytext=(0, 25),
        textcoords='offset points'
    )

# Customize plot
plt.title('Comparación Tiempo de Entrenamiento', fontsize=16)
plt.ylabel('Tiempo (Segundos)')
plt.xlabel('Algoritmo y Objetivo')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title='Desviación Estandar')
plt.tight_layout()

# Save and show
plt.savefig('graphs/training_time_comparison.png',
            dpi=300, bbox_inches='tight')
plt.show()
