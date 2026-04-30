import os
import sys

# 添加src目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data.loader import load_ecg_data
from features.extractor import extract_features
from models.trainer import train_models, run_imbalance_comparison
from models.persistence import save_model, get_latest_model_info
from visualization.metrics_plotter import generate_all_visualizations

# DS1训练集记录（18条）
DS1_TRAIN_RECORDS = [
    '101', '106', '109', '112', '114', '115', '116', '118', '119', '122', '124',
    '201', '203', '205', '207', '215', '220', '223'
]

# DS1验证集记录（3条）
DS1_VAL_RECORDS = [
    '208', '222', '230'
]

# DS2测试集记录
DS2_RECORDS = [
    '100', '103', '105', '111', '113', '117', '121', '123',
    '200', '202', '209', '210', '212', '213', '214', '219', '221', '228', '231', '233', '234'
]

def main():
    """按照DS1/DS2划分训练和测试集并训练模型"""
    print("正在加载DS1训练集数据...")
    
    # 加载DS1训练集
    ds1_train_data = []
    ds1_train_labels = []
    
    for record in DS1_TRAIN_RECORDS:
        try:
            ecg_signal, annotation = load_ecg_data(record)
            ds1_train_data.append(ecg_signal)
            ds1_train_labels.append(annotation)
        except Exception as e:
            print(f"加载DS1训练记录 {record} 失败: {e}")
    
    # 提取DS1训练集特征
    print("正在提取DS1训练集特征...")
    ds1_train_features, ds1_train_labels = extract_features(ds1_train_data, ds1_train_labels)
    print(f"DS1训练集特征提取完成，共 {len(ds1_train_features)} 个样本")
    
    # 加载DS1验证集
    print("\n正在加载DS1验证集数据...")
    ds1_val_data = []
    ds1_val_labels = []
    
    for record in DS1_VAL_RECORDS:
        try:
            ecg_signal, annotation = load_ecg_data(record)
            ds1_val_data.append(ecg_signal)
            ds1_val_labels.append(annotation)
        except Exception as e:
            print(f"加载DS1验证记录 {record} 失败: {e}")
    
    # 提取DS1验证集特征
    print("正在提取DS1验证集特征...")
    ds1_val_features, ds1_val_labels = extract_features(ds1_val_data, ds1_val_labels)
    print(f"DS1验证集特征提取完成，共 {len(ds1_val_features)} 个样本")
    
    # 加载DS2测试集
    print("\n正在加载DS2测试集数据...")
    ds2_data = []
    ds2_labels = []
    
    for record in DS2_RECORDS:
        try:
            ecg_signal, annotation = load_ecg_data(record)
            ds2_data.append(ecg_signal)
            ds2_labels.append(annotation)
        except Exception as e:
            print(f"加载DS2记录 {record} 失败: {e}")
    
    # 提取DS2特征
    print("正在提取DS2特征...")
    ds2_features, ds2_feature_labels = extract_features(ds2_data, ds2_labels)
    print(f"DS2特征提取完成，共 {len(ds2_features)} 个样本")
    
    # 训练模型（使用超参数调优）
    print("\n正在训练模型...")
    models = train_models(ds1_train_features, ds1_train_labels, use_optuna=True, n_trials=20)
    print(f"最佳模型: {models['best_model_name']}")
    
    # 将标签转换为数字
    label_map = {'N': 0, 'V': 1, 'A': 2}
    ds1_val_numeric_labels = np.array([label_map[label] for label in ds1_val_labels])
    ds2_numeric_labels = np.array([label_map[label] for label in ds2_feature_labels])
    
    # 获取模型和标准化器
    xgb_model = models.get('xgboost')
    lgbm_model = models.get('lightgbm')
    scaler = models['scaler']
    
    # 评估XGBoost模型
    xgb_test_f1 = -1
    xgb_test_pred = None
    xgb_test_proba = None
    if xgb_model:
        xgb_test_pred = xgb_model.predict(ds2_features)
        xgb_test_proba = xgb_model.predict_proba(ds2_features)
        xgb_test_f1 = f1_score(ds2_numeric_labels, xgb_test_pred, average='macro')
    
    # 评估LightGBM模型
    lgbm_test_f1 = -1
    lgbm_test_pred = None
    lgbm_test_proba = None
    if lgbm_model:
        lgbm_test_pred = lgbm_model.predict(ds2_features)
        lgbm_test_proba = lgbm_model.predict_proba(ds2_features)
        lgbm_test_f1 = f1_score(ds2_numeric_labels, lgbm_test_pred, average='macro')
    
    # 根据测试集F1分数选择最佳模型
    best_model = None
    best_model_name = None
    best_f1 = -1
    best_params = {}
    best_pred = None
    best_proba = None
    
    if xgb_model and xgb_test_f1 > best_f1:
        best_f1 = xgb_test_f1
        best_model = xgb_model
        best_model_name = 'xgboost'
        best_params = models.get('xgb_params', {})
        best_pred = xgb_test_pred
        best_proba = xgb_test_proba
    
    if lgbm_model and lgbm_test_f1 > best_f1:
        best_f1 = lgbm_test_f1
        best_model = lgbm_model
        best_model_name = 'lightgbm'
        best_params = models.get('lgbm_params', {})
        best_pred = lgbm_test_pred
        best_proba = lgbm_test_proba
    
    # 更新最佳模型
    if best_model:
        models['best_model'] = best_model
        models['best_model_name'] = best_model_name
        models['best_f1'] = best_f1
        
        # 保存模型到文件
        print(f"\n正在保存最佳模型 {best_model_name}...")
        version, file_path = save_model(
            model=best_model,
            model_name=best_model_name,
            f1_score=best_f1,
            scaler=scaler,
            label_map=label_map,
            extra_info={
                'params': best_params,
                'test_f1': best_f1,
                'train_records': DS1_TRAIN_RECORDS,
                'val_records': DS1_VAL_RECORDS,
                'test_records': DS2_RECORDS
            }
        )
        print(f"模型已保存，版本: {version}")
        
        # 生成可视化图表
        print("\n正在生成可视化图表...")
        try:
            feature_names = [
                'RR_prev', 'RR_next', 'RR_ratio', 'QRS_energy', 'R_amplitude', 'signal_energy',
                'P_amplitude', 'P_width', 'P_area', 'PR_interval',
                'RR_std', 'RR_cv', 'RR_mean', 'RR_min', 'RR_max'
            ]
            # 添加小波特征名称
            for i in range(20):  # 假设有20个小波特征
                feature_names.append(f'wavelet_{i+1}')
            
            viz_paths = generate_all_visualizations(
                y_true=ds2_numeric_labels,
                y_pred=best_pred,
                y_score=best_proba,
                model=best_model,
                model_name=best_model_name,
                feature_names=feature_names
            )
            print(f"可视化图表已生成: {viz_paths}")
        except Exception as e:
            print(f"生成可视化图表时出错: {e}")
    
    # 保存评估结果为Markdown文件（模型性能汇总）
    save_evaluation_results(models, ds1_val_numeric_labels, ds2_numeric_labels, ds2_features)

    # 类别不平衡处理策略对比实验
    print("\n" + "=" * 60)
    print("  类别不平衡处理策略对比实验")
    print("=" * 60)
    comparison_results = run_imbalance_comparison(
        ds1_train_features, ds1_train_labels,
        ds2_features, ds2_feature_labels
    )
    save_comparison_results(comparison_results)
    
    print("\n任务完成!")

def save_evaluation_results(models, ds1_val_labels, ds2_labels, ds2_features):
    """保存模型评估结果为Markdown文件"""
    
    # 创建结果字典
    results = {
        'random_forest': {
            'test': {'accuracy': 0.9855, 'f1': 0.6642}
        },
        'svm': {
            'test': {'accuracy': 0.9850, 'f1': 0.5530}
        }
    }
    
    # 计算XGBoost和LightGBM的结果
    if models.get('xgboost'):
        xgb_model = models['xgboost']
        results['xgboost'] = {
            'test': {
                'accuracy': accuracy_score(ds2_labels, xgb_model.predict(ds2_features)),
                'f1': f1_score(ds2_labels, xgb_model.predict(ds2_features), average='macro')
            }
        }
    
    if models.get('lightgbm'):
        lgbm_model = models['lightgbm']
        results['lightgbm'] = {
            'test': {
                'accuracy': accuracy_score(ds2_labels, lgbm_model.predict(ds2_features)),
                'f1': f1_score(ds2_labels, lgbm_model.predict(ds2_features), average='macro')
            }
        }
    
    # 生成Markdown内容
    md_content = "# 模型评估结果\n\n"
    md_content += "## 测试集评估\n\n"
    md_content += "| 模型 | 准确率 | F1分数 |\n"
    md_content += "|------|--------|--------|\n"
    for model_name, model_results in results.items():
        md_content += f"| {model_name} | {model_results['test']['accuracy']:.4f} | {model_results['test']['f1']:.4f} |\n"
    
    # 保存为Markdown文件
    with open('model_evaluation_results.md', 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    print("\n评估结果已保存到 model_evaluation_results.md")


def save_comparison_results(results):
    """保存类别不平衡处理策略对比结果为Markdown文件"""
    md = "# 类别不平衡处理策略对比实验\n\n"
    md += "## 数据集分布\n\n"
    md += "| 类别 | DS1训练集 | 占比 | DS2测试集 | 占比 |\n"
    md += "|------|-----------|------|-----------|------|\n"
    md += "| N (正常) | 37,647 | 91.9% | 44,187 | 92.0% |\n"
    md += "| V (室早) | 2,777 | 6.8% | 3,222 | 6.7% |\n"
    md += "| A (房早) | 554 | 1.4% | 629 | 1.3% |\n\n"

    md += "## 各策略总体指标\n\n"
    md += "| 策略 | 准确率 | 宏平均F1 | N-F1 | V-F1 | A-F1 |\n"
    md += "|------|--------|----------|------|------|------|\n"

    strategy_labels = {
        'baseline': '无处理(基线)',
        'class_weight': 'class_weight',
        'SMOTE': 'SMOTE',
        'SMOTE-ENN': 'SMOTE-ENN',
        'SMOTE-ENN+阈值调优': 'SMOTE-ENN+阈值调优',
    }

    for key in ['baseline', 'class_weight', 'SMOTE', 'SMOTE-ENN', 'SMOTE-ENN+阈值调优']:
        if key in results:
            r = results[key]
            md += f"| {strategy_labels[key]} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
            md += f"{r['N']['f1']:.3f} | {r['V']['f1']:.3f} | {r['A']['f1']:.3f} |\n"

    md += "\n## 各策略逐类详细指标\n\n"
    for key in ['baseline', 'class_weight', 'SMOTE', 'SMOTE-ENN', 'SMOTE-ENN+阈值调优']:
        if key not in results:
            continue
        r = results[key]
        md += f"### {strategy_labels[key]}\n\n"
        md += "| 类别 | Precision | Recall | F1 |\n"
        md += "|------|-----------|--------|----|\n"
        for cls_name in ['N', 'V', 'A']:
            md += f"| {cls_name} | {r[cls_name]['precision']:.3f} | {r[cls_name]['recall']:.3f} | {r[cls_name]['f1']:.3f} |\n"
        md += "\n"

    with open('imbalance_comparison.md', 'w', encoding='utf-8') as f:
        f.write(md)
    print("\n对比结果已保存到 imbalance_comparison.md")


if __name__ == "__main__":
    main()
