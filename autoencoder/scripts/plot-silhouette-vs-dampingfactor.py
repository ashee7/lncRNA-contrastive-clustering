import pandas as pd
import matplotlib.pyplot as plt
import ast
import sys


def plot_silhouette_vs_damping(csv_path, output_path=None):
    df = pd.read_csv(csv_path)

    # Parse damping value from the params dict string
    df['damping'] = df['params'].apply(lambda x: ast.literal_eval(x)['damping'])

    # Drop rows with missing silhouette scores
    df = df.dropna(subset=['silhouette'])

    # Sort by damping factor
    df = df.sort_values('damping')

    # Find best damping
    best_idx = df['silhouette'].idxmax()
    best_damping = df.loc[best_idx, 'damping']
    best_score = df.loc[best_idx, 'silhouette']

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df['damping'], df['silhouette'], color='#4C72B0', linewidth=1.5)

    # Mark the best point
    ax.scatter([best_damping], [best_score], color='#C44E52', zorder=5)
    ax.annotate(
        f'  best: damping={best_damping}, score={best_score:.4f}',
        xy=(best_damping, best_score),
        fontsize=9,
        color='#C44E52',
        va='center'
    )

    ax.set_xlabel('Damping Factor', fontsize=12)
    ax.set_ylabel('Silhouette Score', fontsize=12)
    ax.set_title('Silhouette Score vs Damping Factor', fontsize=13)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {output_path}")
    else:
        plt.show()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python scripts/plot-silhouette-vs-dampingfactor.py <input_csv> [output_image]")
        sys.exit(1)

    csv_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    plot_silhouette_vs_damping(csv_path, output_path)