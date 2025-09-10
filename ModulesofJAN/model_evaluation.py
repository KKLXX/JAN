import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate_model(model, X, y, scaler=None):
    """
    评估模型性能，返回整体指标和每类指标

    参数:
        model: 已训练的分类模型
        X: 特征数据
        y: 真实标签
        scaler: 可选，用于特征缩放的缩放器

    返回:
        dict: 包含"整体指标"和"类别指标"的字典
    """
    # 如果提供了缩放器，则对特征进行缩放
    if scaler:
        X = scaler.transform(X)

    # 使用模型进行预测
    y_pred = model.predict(X)

    # 计算整体指标
    overall = {
        "准确率": accuracy_score(y, y_pred),
        "精确率（加权）": precision_score(y, y_pred, average='weighted'),
        "召回率（加权）": recall_score(y, y_pred, average='weighted'),
        "F1分数（加权）": f1_score(y, y_pred, average='weighted')
    }

    # 计算每个类别的指标
    classes = np.unique(y)
    per_class = {}
    for cls in classes:
        # 将多分类问题转换为二分类问题（当前类别vs其他类别）
        y_binary = (y == cls).astype(int)
        y_pred_binary = (y_pred == cls).astype(int)

        per_class[f"类别{cls}"] = {
            "精确率": precision_score(y_binary, y_pred_binary, zero_division=0),
            "召回率": recall_score(y_binary, y_pred_binary, zero_division=0),
            "F1分数": f1_score(y_binary, y_pred_binary, zero_division=0)
        }

    return {"整体指标": overall, "类别指标": per_class}
