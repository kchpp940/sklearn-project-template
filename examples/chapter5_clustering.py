#!/usr/bin/env python
# coding: utf-8
"""
Chapter 5 - 无监督学习：聚类算法对比与质量评估
==================================================
内部共享评估函数 + 各算法独立训练流程，统一输出聚类质量指标。
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')


def evaluate_clustering(name, model, X):
    """
    Chapter 5 内部共享：聚类质量评估函数

    统一计算 silhouette score、cluster 数量、噪声点比例。

    Parameters:
    -----------
    name : str
        算法名称
    model : sklearn cluster object
        已拟合的聚类模型
    X : array-like
        特征数据

    Returns:
    --------
    labels : array
        聚类标签
    metrics : dict
        包含 silhouette_score, n_clusters, noise_ratio 的字典
    """
    if hasattr(model, 'labels_'):
        labels = model.labels_
    elif hasattr(model, 'predict'):
        labels = model.predict(X)
    else:
        raise ValueError(f"Model {name} has no labels_ or predict method")

    n_samples = len(X)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels[unique_labels != -1])
    noise_ratio = np.sum(labels == -1) / n_samples

    valid_mask = labels != -1
    if n_clusters >= 2 and np.sum(valid_mask) > n_clusters:
        sil_score = silhouette_score(X[valid_mask], labels[valid_mask])
    else:
        sil_score = float('nan')

    metrics = {
        'silhouette_score': sil_score,
        'n_clusters': n_clusters,
        'noise_ratio': noise_ratio
    }

    return labels, metrics


def make_plot_title(algo_name, metrics):
    """
    Chapter 5 内部共享：生成统一格式的图标题
    """
    sil = f"{metrics['silhouette_score']:.3f}" if not np.isnan(metrics['silhouette_score']) else "N/A"
    return (f'{algo_name}\n'
            f'Silhouette: {sil} | '
            f'Clusters: {metrics["n_clusters"]} | '
            f'Noise: {metrics["noise_ratio"]*100:.1f}%')


def print_metrics_table(dataset_name, results):
    """
    Chapter 5 内部共享：打印统一格式的评估指标表格
    """
    print(f"\n--- 数据集: {dataset_name} ---")
    print(f"{'Algorithm':<15} {'Silhouette':>12} {'Clusters':>10} {'Noise %':>10}")
    print("-" * 50)
    for algo_name, metrics in results.items():
        sil = f"{metrics['silhouette_score']:.3f}" if not np.isnan(metrics['silhouette_score']) else "N/A"
        print(f"{algo_name:<15} {sil:>12} {metrics['n_clusters']:>10} {metrics['noise_ratio']*100:>10.1f}")


def prepare_data():
    """
    准备测试数据集
    """
    datasets = {}

    X, y = make_blobs(n_samples=500, centers=3, cluster_std=1.0, random_state=42)
    X = StandardScaler().fit_transform(X)
    datasets['blobs'] = (X, y, 'Gaussian Blobs (3 clusters)')

    X, y = make_moons(n_samples=500, noise=0.1, random_state=42)
    X = StandardScaler().fit_transform(X)
    datasets['moons'] = (X, y, 'Half Moons')

    X, y = make_circles(n_samples=500, noise=0.1, factor=0.5, random_state=42)
    X = StandardScaler().fit_transform(X)
    datasets['circles'] = (X, y, 'Concentric Circles')

    return datasets


def run_kmeans(X, n_clusters=3):
    """
    KMeans 独立训练流程
    """
    print("\n[KMeans] 开始训练...")
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    print(f"[KMeans] 训练完成，inertia_: {model.inertia_:.2f}")
    return model, labels


def run_agglomerative(X, n_clusters=3):
    """
    Agglomerative Clustering 独立训练流程
    """
    print("\n[Agglomerative] 开始训练...")
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    labels = model.fit_predict(X)
    print(f"[Agglomerative] 训练完成，linkage: ward")
    return model, labels


def run_dbscan(X, eps=0.3, min_samples=5):
    """
    DBSCAN 独立训练流程
    """
    print("\n[DBSCAN] 开始训练...")
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    n_noise = np.sum(labels == -1)
    print(f"[DBSCAN] 训练完成，噪声点数: {n_noise}")
    return model, labels


def run_gmm(X, n_components=3):
    """
    GMM 独立训练流程
    """
    print("\n[GMM] 开始训练...")
    model = GaussianMixture(n_components=n_components, random_state=42)
    model.fit(X)
    labels = model.predict(X)
    print(f"[GMM] 训练完成，converged: {model.converged_}")
    return model, labels


def run_all_algorithms(X):
    """
    依次运行所有算法，保留各算法独立训练流程
    """
    results = {}

    model, labels = run_kmeans(X)
    _, metrics = evaluate_clustering('KMeans', model, X)
    results['KMeans'] = {'model': model, 'labels': labels, 'metrics': metrics}

    model, labels = run_agglomerative(X)
    _, metrics = evaluate_clustering('Agglomerative', model, X)
    results['Agglomerative'] = {'model': model, 'labels': labels, 'metrics': metrics}

    model, labels = run_dbscan(X)
    _, metrics = evaluate_clustering('DBSCAN', model, X)
    results['DBSCAN'] = {'model': model, 'labels': labels, 'metrics': metrics}

    model, labels = run_gmm(X)
    _, metrics = evaluate_clustering('GMM', model, X)
    results['GMM'] = {'model': model, 'labels': labels, 'metrics': metrics}

    return results


def plot_dataset_results(ds_name, X, y_true, results, axes_row):
    """
    绘制单个数据集的所有算法结果
    """
    axes_row[0].scatter(X[:, 0], X[:, 1], c=y_true, s=30, cmap='viridis', alpha=0.7)
    axes_row[0].set_title('Ground Truth', fontsize=12, fontweight='bold')
    axes_row[0].set_xticks([])
    axes_row[0].set_yticks([])

    algo_names = ['KMeans', 'Agglomerative', 'DBSCAN', 'GMM']
    for j, algo_name in enumerate(algo_names):
        res = results[algo_name]
        labels = res['labels']
        metrics = res['metrics']

        cmap = plt.cm.viridis
        if -1 in labels:
            colors = labels.copy()
            colors[colors == -1] = cmap.N - 1
            axes_row[j + 1].scatter(X[:, 0], X[:, 1], c=colors, s=30, cmap=cmap, alpha=0.7)
        else:
            axes_row[j + 1].scatter(X[:, 0], X[:, 1], c=labels, s=30, cmap=cmap, alpha=0.7)

        axes_row[j + 1].set_title(make_plot_title(algo_name, metrics), fontsize=10)
        axes_row[j + 1].set_xticks([])
        axes_row[j + 1].set_yticks([])


def main():
    print("=" * 60)
    print("Chapter 5 - 无监督学习：聚类算法对比与质量评估")
    print("=" * 60)

    datasets = prepare_data()

    fig, axes = plt.subplots(len(datasets), 5, figsize=(18, 10))

    for i, (ds_name, (X, y_true, title)) in enumerate(datasets.items()):
        print(f"\n{'=' * 50}")
        print(f"处理数据集: {title}")
        print('=' * 50)

        results = run_all_algorithms(X)

        metrics_only = {k: v['metrics'] for k, v in results.items()}
        print_metrics_table(ds_name, metrics_only)

        plot_dataset_results(ds_name, X, y_true, results, axes[i])

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, 'clustering_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n可视化结果已保存到 {output_path}")
    plt.show()

    print("\n" + "=" * 60)
    print("指标说明:")
    print("  - Silhouette Score: 轮廓系数 [-1, 1]，越大越好")
    print("  - Clusters: 检测到的聚类数量（不含噪声）")
    print("  - Noise %: DBSCAN 标记的噪声点比例")
    print("=" * 60)


if __name__ == '__main__':
    main()
