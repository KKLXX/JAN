from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.cluster import DBSCAN, SpectralClustering
from sklearn.preprocessing import StandardScaler
import numpy as np
from collections import defaultdict
from typing import Dict, List, Any, Optional, Union
import warnings
from scipy.stats import entropy
from sklearn.neighbors import LocalOutlierFactor


class ContrastiveEliminationModule:
    """
    高级对比淘汰模块 (Contrastive Elimination Module, CEM)
    评估模型性能并筛选合格模型，分析模型间一致性，支持多种高级分析技术
    """

    def __init__(self, elimination_threshold: float = 0.3,
                 logger: Optional[Any] = None,
                 consistency_method: str = 'dbscan',
                 use_adaptive_threshold: bool = True):
        """
        初始化CEM模块

        Args:
            elimination_threshold: 基础淘汰阈值
            logger: 日志记录器
            consistency_method: 一致性分析方法 ('dbscan', 'spectral', 'hierarchical')
            use_adaptive_threshold: 是否使用自适应阈值
        """
        self.elimination_threshold = elimination_threshold
        self.logger = logger
        self.consistency_method = consistency_method
        self.use_adaptive_threshold = use_adaptive_threshold

        # 性能指标
        self.class_performance = None
        self.model_detailed_metrics = None

        # 一致性分析
        self.model_consistency_ = {}
        self.majority_agreement_ = {}
        self.consistency_clusters_ = {}
        self.consistency_entropy_ = {}

        # 合格模型
        self.qualified_models_ = {}
        self.model_weights_ = {}

        # 高级分析结果
        self.outlier_models_ = {}
        self.performance_trends_ = {}

    def _log(self, message: str, level: str = 'info') -> None:
        """统一日志处理方法"""
        if self.logger:
            log_method = getattr(self.logger, level, self.logger.info)
            log_method(message)
        else:
            print(f"[{level.upper()}] {message}")

    def _calculate_comprehensive_metrics(self, y_true: np.ndarray,
                                         y_pred: np.ndarray) -> Dict[str, float]:
        """计算综合性能指标"""
        metrics = {
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'accuracy': np.mean(y_true == y_pred)
        }
        return metrics

    def _determine_adaptive_threshold(self, scores: List[float]) -> float:
        """基于统计特性确定自适应阈值"""
        if len(scores) < 3:
            return self.elimination_threshold

        scores_arr = np.array(scores)
        q1 = np.percentile(scores_arr, 25)
        q3 = np.percentile(scores_arr, 75)
        iqr = q3 - q1

        # 使用IQR方法确定阈值
        adaptive_threshold = max(self.elimination_threshold, q1 - 1.5 * iqr)
        return float(adaptive_threshold)

    def evaluate(self, models: Dict[str, Any], X_val: np.ndarray,
                 y_val: np.ndarray, all_classes_: List[Any],
                 weight_metric: str = 'f1', min_qualified_models: int = 2,
                 use_class_weights: bool = True) -> None:
        """
        高级模型性能评估与筛选

        Args:
            models: 训练好的模型字典
            X_val: 验证特征
            y_val: 验证标签
            all_classes_: 所有类别列表
            weight_metric: 主要权重指标
            min_qualified_models: 每个类别至少保留的合格模型数
            use_class_weights: 是否使用类别权重
        """
        self._log("\n===== 高级对比淘汰模块 - 性能评估 =====")
        self.class_performance = {cls: {} for cls in all_classes_}
        self.model_detailed_metrics = {name: {} for name in models.keys()}
        self.qualified_models_ = {cls: [] for cls in all_classes_}
        self.model_weights_ = {cls: {} for cls in all_classes_}

        # 计算类别权重（如果启用）
        class_weights = {}
        if use_class_weights:
            class_counts = np.bincount(y_val)
            total_samples = len(y_val)
            class_weights = {cls: total_samples / (len(all_classes_) * count)
                             for cls, count in enumerate(class_counts) if count > 0}

        # 评估每个模型
        for name, model in models.items():
            try:
                y_pred = model.predict(X_val)

                # 检查预测有效性
                invalid_mask = ~np.isin(y_pred, all_classes_)
                if np.any(invalid_mask):
                    invalid_count = np.sum(invalid_mask)
                    self._log(f"模型 {name} 有 {invalid_count} 个无效预测", 'warning')
                    # 将无效预测替换为随机有效类别
                    valid_classes = [c for c in all_classes_]
                    y_pred[invalid_mask] = np.random.choice(valid_classes, invalid_count)

                # 计算每个类别的详细指标
                for cls in all_classes_:
                    y_val_binary = (y_val == cls).astype(int)
                    y_pred_binary = (y_pred == cls).astype(int)

                    metrics = self._calculate_comprehensive_metrics(y_val_binary, y_pred_binary)
                    self.class_performance[cls][name] = metrics[weight_metric]
                    self.model_detailed_metrics[name][cls] = metrics

            except Exception as e:
                self._log(f"评估模型 {name} 时出错: {str(e)}", 'error')
                continue

        # 输出详细指标
        self._print_detailed_metrics(all_classes_, weight_metric)

        # 筛选合格模型并计算权重
        for cls in all_classes_:
            model_scores = [(name, self.class_performance[cls][name])
                            for name in models.keys()
                            if name in self.class_performance[cls]]

            if not model_scores:
                self._log(f"类别 {cls} 无有效模型分数", 'warning')
                continue

            # 使用自适应阈值
            scores = [score for _, score in model_scores]
            current_threshold = (self._determine_adaptive_threshold(scores)
                                 if self.use_adaptive_threshold
                                 else self.elimination_threshold)

            # 筛选合格模型
            qualified = [name for name, score in model_scores
                         if score >= current_threshold]

            # 确保最小数量
            if len(qualified) < min_qualified_models:
                self._log(f"类别 {cls} 合格模型不足，选择前{min_qualified_models}个", 'warning')
                sorted_models = sorted(model_scores, key=lambda x: x[1], reverse=True)
                qualified = [name for name, _ in sorted_models[:min_qualified_models]]

            self.qualified_models_[cls] = qualified

            # 计算模型权重（基于性能分数）
            total_score = sum(self.class_performance[cls][name] for name in qualified)
            if total_score > 0:
                for name in qualified:
                    weight = (self.class_performance[cls][name] / total_score *
                              class_weights.get(cls, 1.0))
                    self.model_weights_[cls][name] = weight
            else:
                # 平均分配权重
                equal_weight = 1.0 / len(qualified) * class_weights.get(cls, 1.0)
                for name in qualified:
                    self.model_weights_[cls][name] = equal_weight

            self._log(f"类别 {cls} 合格模型 ({len(qualified)}个): {qualified}")

    def _print_detailed_metrics(self, all_classes_: List[Any],
                                primary_metric: str) -> None:
        """输出详细的性能指标报告"""
        self._log("\n===== 详细性能指标报告 =====")

        # 按模型输出
        for model_name, metrics_dict in self.model_detailed_metrics.items():
            self._log(f" 模型 {model_name} 性能:")
            for cls in all_classes_:
                if cls in metrics_dict:
                    metrics = metrics_dict[cls]
                    status = " 保留" if metrics[primary_metric] >= self.elimination_threshold else "淘汰"
                    metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
                    self._log(f"  类别 {cls}: {metrics_str} ({status})")

        # 按类别统计
        self._log("\n===== 按类别统计 =====")
        for cls in all_classes_:
            qualified_count = len(self.qualified_models_[cls])
            total_count = len([name for name in self.model_detailed_metrics
                               if cls in self.model_detailed_metrics[name]])
            self._log(f"类别 {cls}: {qualified_count}/{total_count} 个合格模型")

    def analyze_consistency(self, models: Dict[str, Any], X_val: np.ndarray,
                            y_val: np.ndarray, advanced_analysis: bool = True) -> None:
        """
        高级一致性分析

        Args:
            models: 模型字典
            X_val: 验证特征
            y_val: 验证标签
            advanced_analysis: 是否进行高级分析
        """
        self._log("\n===== 高级一致性分析 =====")
        model_names = list(models.keys())

        if len(model_names) < 2:
            self._log("模型数量不足，跳过一致性分析")
            return

        # 获取所有预测
        all_predictions = []
        valid_models = []

        for name in model_names:
            try:
                pred = models[name].predict(X_val)
                all_predictions.append(pred)
                valid_models.append(name)
            except Exception as e:
                self._log(f"模型 {name} 预测失败: {str(e)}", 'warning')
                continue

        if len(valid_models) < 2:
            self._log("有效模型数量不足", 'warning')
            return

        all_predictions = np.array(all_predictions)
        n_samples, n_models = len(y_val), len(valid_models)

        # 1. 计算一致性矩阵
        self._calculate_consistency_matrix(valid_models, all_predictions)

        # 2. 多数一致性分析
        self._calculate_majority_agreement(valid_models, all_predictions, n_samples)

        # 3. 高级聚类分析
        self._perform_advanced_clustering(valid_models, all_predictions)

        # 4. 高级分析（如果启用）
        if advanced_analysis:
            self._perform_advanced_analysis(valid_models, all_predictions, y_val)

        self._log("===== 一致性分析完成 =====")

    def _calculate_consistency_matrix(self, model_names: List[str],
                                      all_predictions: np.ndarray) -> None:
        """计算一致性矩阵"""
        self.model_consistency_ = defaultdict(dict)
        n_models = len(model_names)

        for i in range(n_models):
            for j in range(i + 1, n_models):
                agreement = np.mean(all_predictions[i] == all_predictions[j])
                self.model_consistency_[model_names[i]][model_names[j]] = agreement
                self.model_consistency_[model_names[j]][model_names[i]] = agreement
                self._log(f"{model_names[i]}{model_names[j]}: {agreement:.4f}", 'debug')

    def _calculate_majority_agreement(self, model_names: List[str],
                                      all_predictions: np.ndarray,
                                      n_samples: int) -> None:
        """计算多数一致性"""
        self.majority_agreement_ = {}

        # 计算多数投票
        majority_votes = []
        for s in range(n_samples):
            pred_counts = defaultdict(int)
            for m in range(len(model_names)):
                pred_counts[all_predictions[m, s]] += 1
            majority_cls = max(pred_counts, key=pred_counts.get)
            majority_votes.append(majority_cls)

        # 计算每个模型与多数投票的一致性
        for i, name in enumerate(model_names):
            agreement = np.mean(all_predictions[i] == majority_votes)
            self.majority_agreement_[name] = agreement
            self._log(f"模型 {name} 与多数投票一致性: {agreement:.4f}")

    def _perform_advanced_clustering(self, model_names: List[str],
                                     all_predictions: np.ndarray, clustering=None) -> None:
        """执行高级聚类分析"""
        n_models = len(model_names)

        # 构建一致性距离矩阵
        dist_matrix = np.zeros((n_models, n_models))
        for i in range(n_models):
            for j in range(n_models):
                if i == j:
                    dist_matrix[i, j] = 0
                else:
                    dist_matrix[i, j] = 1 - self.model_consistency_[model_names[i]][model_names[j]]

        # 根据选择的方法进行聚类
        if self.consistency_method == 'dbscan':
            clustering = DBSCAN(eps=0.15, min_samples=2, metric='precomputed').fit(dist_matrix)
        elif self.consistency_method == 'spectral':
            clustering = SpectralClustering(n_clusters=min(3, n_models),
                                            affinity='precomputed',
                                            random_state=42).fit(1 - dist_matrix)
        else:
            # 默认使用层次聚类
            from scipy.cluster.hierarchy import linkage, fcluster
            Z = linkage(dist_matrix, 'ward')
            clustering_labels = fcluster(Z, 2, criterion='maxclust')
            clustering.labels_ = clustering_labels - 1  # 转换为0开始的标签

        # 组织聚类结果
        self.consistency_clusters_ = defaultdict(list)
        for idx, label in enumerate(clustering.labels_):
            self.consistency_clusters_[label].append(model_names[idx])

        self._log(f"聚类结果: {dict(self.consistency_clusters_)}")

    def _perform_advanced_analysis(self, model_names: List[str],
                                   all_predictions: np.ndarray,
                                   y_true: np.ndarray) -> None:
        """执行高级分析"""
        n_models = len(model_names)

        # 1. 计算预测熵（不确定性分析）
        self.consistency_entropy_ = {}
        for i, name in enumerate(model_names):
            pred_entropy = entropy(np.bincount(all_predictions[i]) / len(y_true))
            self.consistency_entropy_[name] = pred_entropy
            self._log(f"模型 {name} 预测熵: {pred_entropy:.4f}", 'debug')

        # 2. 异常检测
        self._detect_outlier_models(model_names, all_predictions, y_true)

        # 3. 性能趋势分析
        self._analyze_performance_trends(model_names, all_predictions, y_true)

    def _detect_outlier_models(self, model_names: List[str],
                               all_predictions: np.ndarray,
                               y_true: np.ndarray) -> None:
        """检测异常模型"""
        # 使用LOF进行异常检测
        accuracy_scores = []
        for i in range(len(model_names)):
            accuracy = np.mean(all_predictions[i] == y_true)
            accuracy_scores.append([accuracy])

        if len(accuracy_scores) > 2:
            lof = LocalOutlierFactor(n_neighbors=min(3, len(accuracy_scores) - 1))
            outlier_labels = lof.fit_predict(accuracy_scores)

            self.outlier_models_ = {
                'outliers': [model_names[i] for i, label in enumerate(outlier_labels) if label == -1],
                'inliers': [model_names[i] for i, label in enumerate(outlier_labels) if label == 1]
            }

            if self.outlier_models_['outliers']:
                self._log(f"检测到异常模型: {self.outlier_models_['outliers']}", 'warning')

    def _analyze_performance_trends(self, model_names: List[str],
                                    all_predictions: np.ndarray,
                                    y_true: np.ndarray) -> None:
        """分析性能趋势"""
        # 计算每个样本的模型一致性与准确率的关系
        sample_agreement = np.mean(all_predictions == all_predictions[0], axis=0)  # 简化计算
        sample_accuracy = (all_predictions[0] == y_true).astype(float)  # 使用第一个模型作为参考

        correlation = np.corrcoef(sample_agreement, sample_accuracy)[0, 1]
        self._log(f"样本一致性与准确率相关性: {correlation:.4f}", 'debug')

    def get_ensemble_weights(self) -> Dict[Any, Dict[str, float]]:
        """获取集成权重"""
        return self.model_weights_

    def get_qualified_models(self) -> Dict[Any, List[str]]:
        """获取合格模型"""
        return self.qualified_models_

    def get_consistency_report(self) -> Dict[str, Any]:
        """获取一致性分析报告"""
        return {
            'pairwise_consistency': dict(self.model_consistency_),
            'majority_agreement': self.majority_agreement_,
            'clusters': dict(self.consistency_clusters_),
            'entropy': self.consistency_entropy_,
            'outliers': self.outlier_models_
        }

    def get_detailed_metrics(self) -> Dict[str, Any]:
        """获取详细指标"""
        return self.model_detailed_metrics