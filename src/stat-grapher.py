import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from io import StringIO

sns.set_context("paper")
# Read CSV data
df = pd.read_csv("stats.csv")

# Filter only relevant metrics
plot_df = df[df['Metric'].isin(['R2', 'MAE', 'MSE'])]

# Create custom labels and ordering
data_type_labels = {'Real': 'Observaciones', 'Mix': 'Datos Mixtos'}
target_order = ['X', 'Y', 'XY']
algorithm_order = ['Random Forest', 'XGBoost', 'SVM', 'ANN']
metric_titles = {'R2': 'Puntuación R²',
                 'MAE': 'Error Absoluto Medio', 'MSE': 'Error Cuadrático Medio'}

# Create plots for each metric
for metric in ['R2', 'MAE', 'MSE']:
    plt.figure(figsize=(18, 10))
    metric_df = plot_df[plot_df['Metric'] == metric]

    # Create subplot grid: 2 rows (Real/Mix), 3 columns (X/Y/XY)
    for i, data_type in enumerate(['Real', 'Mix']):
        for j, target in enumerate(target_order):
            ax = plt.subplot2grid((2, 3), (i, j))
            subset = metric_df[(metric_df['DataType'] == data_type) &
                               (metric_df['Target'] == target)]

            # Create barplot
            sns.barplot(
                data=subset,
                x='Algorithm',
                y='Mean',
                order=algorithm_order,
                palette='tab10',
                hue='Algorithm',
                alpha=.8,
                legend=False,
                ax=ax
            )

            # Add data labels
            for p in ax.patches:
                ax.annotate(
                    f"{p.get_height():.3f}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', fontsize=14, color='black',
                    xytext=(0, 8), textcoords='offset points'
                )

            # Customize subplot
            ax.set_title(
                f"{data_type_labels[data_type]} - Objetivo {target}", fontsize=12)
            ax.set_ylabel(metric_titles[metric] if j == 0 else '')
            ax.set_xlabel('')
            ax.grid(True, linestyle='--', alpha=0.3)

            # Special handling for R², MAE, MSE
            if metric == 'R2':
                ax.axhline(0, color='red', linestyle='--', alpha=0.7)
                ax.axhline(1, color='green', linestyle='--', alpha=0.7)
                ax.set_ylim(top=1.1)

            if metric == 'MAE':
                ax.set_ylim(top=0.48)

            if metric == 'MSE':
                ax.set_ylim(top=0.32)

    plt.suptitle(
        f"Comparación {metric_titles[metric]} - Promedio", fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(f'bar_graphs/{metric}_comparison-Mean.png',
                dpi=300, bbox_inches='tight')
    plt.show()
