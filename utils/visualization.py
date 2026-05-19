import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def get_visualization_generators(task_type, y_true, y_pred):
    if task_type == 'classification':
        return [
            ('confusion_matrix.png', _make_confusion_matrix(y_true, y_pred), 'Confusion matrix heatmap'),
            ('metrics_bar.png', _make_metrics_bar(y_true, y_pred), 'Classification metrics bar chart'),
        ]
    elif task_type == 'regression':
        return [
            ('prediction_scatter.png', _make_prediction_scatter(y_true, y_pred), 'True vs predicted values scatter plot'),
            ('residuals_hist.png', _make_residuals_hist(y_true, y_pred), 'Residual distribution plots'),
        ]
    return []


def _make_confusion_matrix(y_true, y_pred):
    def plot(save_path):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Confusion matrix saved to {save_path}")
    return plot


def _make_metrics_bar(y_true, y_pred):
    def plot(save_path):
        labels = np.unique(y_true)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None)

        x = np.arange(len(labels))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 6))
        rects1 = ax.bar(x - width, precision, width, label='Precision')
        rects2 = ax.bar(x, recall, width, label='Recall')
        rects3 = ax.bar(x + width, f1, width, label='F1-Score')

        ax.set_ylabel('Score')
        ax.set_title('Classification Metrics by Class')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_ylim([0, 1.05])

        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.2f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)

        autolabel(rects1)
        autolabel(rects2)
        autolabel(rects3)

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Metrics bar plot saved to {save_path}")
    return plot


def _make_prediction_scatter(y_true, y_pred):
    def plot(save_path):
        plt.figure(figsize=(8, 6))
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction', alpha=0.7)
        plt.scatter(y_true, y_pred, alpha=0.6, s=50)
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.title('True vs Predicted Values')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Prediction scatter plot saved to {save_path}")
    return plot


def _make_residuals_hist(y_true, y_pred):
    def plot(save_path):
        residuals = y_true - y_pred

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].scatter(y_pred, residuals, alpha=0.6, s=50)
        axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.7)
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residuals vs Predicted Values')
        axes[0].grid(True, alpha=0.3)

        sns.histplot(residuals, kde=True, ax=axes[1], bins=20)
        axes[1].axvline(x=0, color='r', linestyle='--', alpha=0.7)
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Residual Distribution')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Residuals histogram saved to {save_path}")
    return plot
