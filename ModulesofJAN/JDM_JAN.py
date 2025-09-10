import numpy as np
from collections import defaultdict


class JointDecisionModule:
    """
    联合决策模块 (Joint Decision Module, JDM)
    生成最终预测结果
    """

    def __init__(self, conf_threshold=0.5, consensus_threshold=0.5,
                 confidence_gap_threshold=0.1, logger=None):
        self.conf_threshold = conf_threshold
        self.consensus_threshold = consensus_threshold
        self.confidence_gap_threshold = confidence_gap_threshold
        self.logger = logger

    def _log(self, message, level='info'):
        """统一日志处理方法"""
        if self.logger:
            if level == 'info':
                self.logger.info(message)
            elif level == 'warning':
                self.logger.warning(message)
            elif level == 'error':
                self.logger.error(message)
            elif level == 'debug':
                self.logger.debug(message)
        else:
            print(f"[{level.upper()}] {message}")

    def predict(self, X, scaler, models, supports_proba_, non_proba_model_preds_,
                all_classes_, class_to_idx_, qualified_models_, adjusted_weights_,
                model_consistency_, majority_agreement_, consistency_clusters_):
        """
        联合决策生成最终预测
        Args:
            X: 输入特征
            scaler: 标准化器
            models: 训练好的模型
            supports_proba_: 模型是否支持概率预测
            non_proba_model_preds_: 非概率模型的预测结果
            all_classes_: 所有类别
            class_to_idx_: 类别到索引的映射
            qualified_models_: 每个类别的合格模型
            adjusted_weights_: 调整后的权重
            model_consistency_: 模型间一致性
            majority_agreement_: 与多数预测的一致性
            consistency_clusters_: 一致性聚类结果
        Returns:
            最终预测结果
        """
        self._log("\n===== 联合决策模块 (JDM) - 开始预测 =====")
        if not models:
            raise RuntimeError("没有可用的模型进行预测")

        X_scaled = scaler.transform(X)
        n_samples = X_scaled.shape[0]
        model_names = list(models.keys())
        final_predictions = []

        # 获取所有模型的预测结果和置信度
        all_predictions, all_confidences, all_probabilities = self._collect_predictions(
            X_scaled, model_names, models, supports_proba_,
            non_proba_model_preds_, all_classes_, class_to_idx_
        )

        # 逐样本预测
        for i in range(n_samples):
            # 第一层：高置信-高一致优先
            final_cls = self._high_confidence_strategy(
                i, all_predictions, all_confidences, model_names,
                qualified_models_, model_consistency_,
                majority_agreement_, consistency_clusters_
            )
            if final_cls is not None:
                final_predictions.append(final_cls)
                continue

            # 第二层：类别得分排序
            final_cls = self._class_score_strategy(
                i, all_predictions, all_confidences, all_probabilities,
                model_names, all_classes_, class_to_idx_,
                qualified_models_, adjusted_weights_
            )
            if final_cls is not None:
                final_predictions.append(final_cls)
                continue

            # 第三层：保底策略
            final_cls = self._fallback_strategy(
                i, all_predictions, model_names, all_classes_
            )
            final_predictions.append(final_cls)

        self._log(f"===== 联合决策模块 (JDM) 完成，处理 {n_samples} 个样本 =====")
        return np.array(final_predictions)

    def _collect_predictions(self, X_scaled, model_names, models, supports_proba_,
                             non_proba_model_preds_, all_classes_, class_to_idx_):
        """收集所有模型的预测结果、置信度和概率"""
        all_predictions = []
        all_confidences = []
        all_probabilities = []
        n_classes = len(all_classes_)

        for name in model_names:
            model = models[name]
            preds = model.predict(X_scaled)
            # 记录预测出无效类别的情况
            invalid_preds = [p for p in preds if p == -1]
            if invalid_preds:
                self._log(f"模型 {name} 预测出无效类别 -1，共 {len(invalid_preds)} 个样本", level='warning')
            all_predictions.append(preds)

            # 处理置信度和概率
            if supports_proba_[name]:
                proba = model.predict_proba(X_scaled)
                all_confidences.append(np.max(proba, axis=1))
                all_probabilities.append(proba)
            else:
                # 非概率模型的置信度
                if name in non_proba_model_preds_:
                    train_preds = non_proba_model_preds_[name]['train']
                    train_labels = non_proba_model_preds_[name]['train_labels']
                    train_acc = np.mean(train_preds == train_labels)
                    all_confidences.append(np.full(len(preds), train_acc))
                else:
                    all_confidences.append(np.full(len(preds), 0.5))

                # 生成伪概率
                proba = np.zeros((len(preds), n_classes))
                for i, cls in enumerate(preds):
                    if cls not in class_to_idx_:
                        self._log(f"模型 {name} 预测出无效类别 {cls}，样本索引 {i}，已映射到默认类别", level='warning')
                        cls = all_classes_[0]  # 映射到第一个有效类别
                    cls_idx = class_to_idx_[cls]
                    proba[i, cls_idx] = 1.0
                proba = (proba + 1e-6) / (1 + n_classes * 1e-6)
                all_probabilities.append(proba)

        return np.array(all_predictions), np.array(all_confidences), np.array(all_probabilities)

    def _high_confidence_strategy(self, sample_idx, all_predictions, all_confidences, model_names,
                                  qualified_models_, model_consistency_, majority_agreement_,
                                  consistency_clusters_):
        """高置信-高一致优先策略"""
        pred_counts = defaultdict(float)
        for j, name in enumerate(model_names):
            pred_cls = all_predictions[j, sample_idx]
            # 跳过无效类别
            if pred_cls not in qualified_models_:
                self._log(f"样本 {sample_idx} 存在无效预测类别 {pred_cls}（模型 {name}），已跳过", level='debug')
                continue
            if name in qualified_models_[pred_cls]:
                # 计算该模型的权重：与多数预测的一致性 × 聚类内一致性
                cluster_id = next(k for k, v in consistency_clusters_.items() if name in v)
                cluster = consistency_clusters_[cluster_id]
                cluster_consistency = np.mean(
                    [model_consistency_[name][m] for m in cluster if m != name]) if len(cluster) > 1 else 1.0
                weight = majority_agreement_[name] * cluster_consistency
                pred_counts[pred_cls] += weight

        total_votes = sum(pred_counts.values())
        if total_votes == 0:
            return None

        # 计算共识比例
        consensus = {cls: cnt / total_votes for cls, cnt in pred_counts.items()}

        # 筛选高置信高一致性的预测
        high_conf_high_consensus = []
        for cls, ratio in consensus.items():
            pred_model_indices = [j for j, name in enumerate(model_names)
                                  if all_predictions[j, sample_idx] == cls and
                                  name in qualified_models_[cls]]

            if pred_model_indices and ratio >= self.consensus_threshold:
                avg_conf = np.mean([all_confidences[j, sample_idx] for j in pred_model_indices])
                if avg_conf >= self.conf_threshold:
                    high_conf_high_consensus.append((cls, ratio * avg_conf))

        if high_conf_high_consensus:
            return max(high_conf_high_consensus, key=lambda x: x[1])[0]
        return None

    def _class_score_strategy(self, sample_idx, all_predictions, all_confidences, all_probabilities,
                              model_names, all_classes_, class_to_idx_, qualified_models_, adjusted_weights_):
        """类别得分排序策略"""
        class_scores = defaultdict(float)
        for cls in all_classes_:
            qualified_models = [j for j, name in enumerate(model_names)
                                if name in qualified_models_[cls]]

            if not qualified_models:
                continue

            # 计算预测差异度
            diffs = []
            for j in qualified_models:
                proba = all_probabilities[j, sample_idx]
                cls_idx = class_to_idx_[cls]
                sorted_probs = np.sort(proba)[::-1]
                if sorted_probs[0] == proba[cls_idx]:
                    conf_diff = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
                    diffs.append(conf_diff)

            if diffs:
                avg_diff = np.mean(diffs)
                if avg_diff >= self.confidence_gap_threshold:
                    for j in qualified_models:
                        name = model_names[j]
                        conf_factor = all_confidences[j, sample_idx]
                        weight = adjusted_weights_[cls][name] * conf_factor
                        class_scores[cls] += weight * (1 + avg_diff)

        return max(class_scores, key=class_scores.get) if class_scores else None

    def _fallback_strategy(self, sample_idx, all_predictions, model_names, all_classes_):
        """保底策略"""
        pred_counts = defaultdict(int)
        for j, name in enumerate(model_names):
            pred_cls = all_predictions[j, sample_idx]
            if pred_cls in all_classes_:  # 只考虑有效类别
                pred_counts[pred_cls] += 1

        if pred_counts:
            return max(pred_counts, key=pred_counts.get)
        return all_classes_[0]  # 最终保底
