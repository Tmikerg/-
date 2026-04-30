import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 图表保存目录
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'results', 'figures')

def ensure_dir():
    """确保保存目录存在"""
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

def plot_confusion_matrix(y_true, y_pred, labels=None, model_name='model', save_path=None):
    """
    绘制混淆矩阵热力图
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
        labels: 标签名称列表
        model_name: 模型名称
        save_path: 保存路径
    
    返回:
        save_path: 保存的文件路径
    """
    ensure_dir()
    
    if labels is None:
        labels = ['正常(N)', '室早(V)', '房早(A)']
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    
    # 计算百分比
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                ax=ax, cbar_kws={'label': '数量'})
    
    # 添加百分比注释
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.texts[i * len(labels) + j]
            text.set_text(f'{cm[i, j]}\n({cm_percent[i, j]:.1f}%)')
    
    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title(f'{model_name} - 混淆矩阵', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # 保存图片
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, f'{model_name}_confusion_matrix.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"混淆矩阵已保存: {save_path}")
    return save_path

def plot_roc_curve(y_true, y_score, labels=None, model_name='model', save_path=None):
    """
    绘制多分类ROC曲线
    
    参数:
        y_true: 真实标签
        y_score: 预测概率
        labels: 标签名称列表
        model_name: 模型名称
        save_path: 保存路径
    
    返回:
        save_path: 保存的文件路径
    """
    ensure_dir()
    
    if labels is None:
        labels = ['正常(N)', '室早(V)', '房早(A)']
    
    # 将标签二值化
    n_classes = len(labels)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    
    # 计算每个类别的ROC曲线和AUC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # 计算微平均ROC曲线和AUC
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # 绘制ROC曲线
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, color in zip(range(n_classes), colors):
        ax.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{labels[i]} (AUC = {roc_auc[i]:.3f})')
    
    # 绘制微平均ROC曲线
    ax.plot(fpr["micro"], tpr["micro"], color='deeppink', lw=2, linestyle=':',
            label=f'微平均 (AUC = {roc_auc["micro"]:.3f})')
    
    # 绘制对角线
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='随机分类器')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('假阳性率 (False Positive Rate)', fontsize=12)
    ax.set_ylabel('真阳性率 (True Positive Rate)', fontsize=12)
    ax.set_title(f'{model_name} - ROC曲线', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, f'{model_name}_roc_curve.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"ROC曲线已保存: {save_path}")
    return save_path

def plot_feature_importance(model, feature_names=None, model_name='model', top_n=20, save_path=None):
    """
    绘制特征重要性图
    
    参数:
        model: 训练好的模型（XGBoost或LightGBM）
        feature_names: 特征名称列表
        model_name: 模型名称
        top_n: 显示前N个重要特征
        save_path: 保存路径
    
    返回:
        save_path: 保存的文件路径
    """
    ensure_dir()
    
    # 获取特征重要性
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        print("模型不支持特征重要性")
        return None
    
    # 获取特征名称
    if feature_names is None:
        feature_names = [f'特征{i+1}' for i in range(len(importances))]
    
    # 创建DataFrame
    import pandas as pd
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    })
    
    # 按重要性排序
    importance_df = importance_df.sort_values('importance', ascending=True).tail(top_n)
    
    # 绘制条形图
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
    bars = ax.barh(importance_df['feature'], importance_df['importance'], color=colors)
    
    ax.set_xlabel('重要性', fontsize=12)
    ax.set_ylabel('特征', fontsize=12)
    ax.set_title(f'{model_name} - 特征重要性 (Top {top_n})', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # 添加数值标签
    for bar in bars:
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    
    # 保存图片
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, f'{model_name}_feature_importance.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"特征重要性图已保存: {save_path}")
    return save_path

def generate_all_visualizations(y_true, y_pred, y_score, model, model_name='model', feature_names=None):
    """
    生成所有可视化图表
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
        y_score: 预测概率
        model: 训练好的模型
        model_name: 模型名称
        feature_names: 特征名称列表
    
    返回:
        paths: 图表路径字典
    """
    paths = {}
    
    # 混淆矩阵
    paths['confusion_matrix'] = plot_confusion_matrix(y_true, y_pred, model_name=model_name)
    
    # ROC曲线
    paths['roc_curve'] = plot_roc_curve(y_true, y_score, model_name=model_name)
    
    # 特征重要性
    if feature_names:
        paths['feature_importance'] = plot_feature_importance(model, feature_names, model_name=model_name)
    
    return paths
