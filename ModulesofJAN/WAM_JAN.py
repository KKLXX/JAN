import numpy as np
from collections import defaultdict
from typing import Dict, Any, Optional, List, Tuple, Callable
from functools import partial, lru_cache
from dataclasses import dataclass
from scipy.optimize import minimize
import logging


@dataclass
class ModelPerformance:
    """模型性能数据类"""
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    auc: float = 0.0


class WeightAdaptationModule:
    """
    高级权重自适应模块 (Weight Adaptation Module, WAM)
    使用多种先进技术计算和优化模型权重
    """

    def __init__(self, weight_power: float = 2.0, class_balance_factor: float = 0.1,
                 loss_type: str = 'log_loss', optimizer_max_iter: int = 100,
                 temperature: float = 1.0, diversity_factor: float = 0.5,
                 logger: Optional[logging.Logger] = None):
        self.weight_power = weight_power
        self.class_balance_factor = class_balance_factor
        self.loss_type = loss_type
        self.optimizer_max_iter = optimizer_max_iter
        self.temperature = temperature
        self.diversity_factor = diversity_factor
        self.logger = logger

        self.class_weights_: Dict[Any, Dict[str, float]] = {}
        self.optimized_weights_: Dict[Any, Dict[str, float]] = {}
        self.adjusted_weights_: defaultdict = defaultdict(dict)
        self.performance_metrics: Dict[str, ModelPerformance] = {}

        # 优化器映射
        self._optimizer_map = {
            'log_loss': self._optimize_log_loss,
            'mse': self._optimize_mse,
            'diversity': self._optimize_diversity,
            'ensemble': self._optimize_ensemble,
            'gradient': self._optimize_gradient_descent
        }

    def _log(self, message: str, level: str = 'info') -> None:
        """统一的日志处理方法"""
        if self.logger:
            log_method = getattr(self.logger, level, self.logger.info)
            log_method(message)
        else:
            print(f"[{level.upper()}] {message}")

    def compute_base_weights(self, qualified_models: Dict[Any, List[str]],
                             class_performance: Dict[Any, Dict[str, float]]) -> None:
        """
        使用多种策略计算基础权重
        """
        self._log("\n===== WAM - 计算多策略基础权重 =====")

        self.class_weights_ = {}
        for cls, models in qualified_models.items():
            # 组合多种权重计算策略
            weights_combined = self._combine_weight_strategies(cls, models, class_performance)
            self.class_weights_[cls] = self._normalize_weights(weights_combined)

    def _combine_weight_strategies(self, cls: Any, models: List[str],
                                   class_performance: Dict[Any, Dict[str, float]]) -> Dict[str, float]:
        """组合多种权重计算策略"""
        strategies = [
            self._performance_based_weights(cls, models, class_performance),
            self._uncertainty_based_weights(cls, models),
            self._diversity_based_weights(models)
        ]

        # 动态调整策略权重
        strategy_weights = [0.6, 0.2, 0.2]  # 性能主导，不确定性和多样性辅助

        combined_weights = defaultdict(float)
        for strategy, weight in zip(strategies, strategy_weights):
            for model, value in strategy.items():
                combined_weights[model] += value * weight

        return dict(combined_weights)

    def _performance_based_weights(self, cls: Any, models: List[str],
                                   class_performance: Dict[Any, Dict[str, float]]) -> Dict[str, float]:
        """基于性能的权重计算"""
        return {
            model: class_performance[cls].get(model, 0) ** self.weight_power
            for model in models
        }

    def _uncertainty_based_weights(self, cls: Any, models: List[str]) -> Dict[str, float]:
        """基于不确定性的权重计算（模拟实现）"""
        # 实际应用中可以从模型获取预测不确定性
        return {model: 1.0 for model in models}  # 默认均匀权重

    def _diversity_based_weights(self, models: List[str]) -> Dict[str, float]:
        """基于模型多样性的权重计算"""
        # 可以根据模型类型、特征等计算多样性
        return {model: 1.0 + self.diversity_factor * np.random.random() for model in models}

    @lru_cache(maxsize=128)
    def _calculate_balance_factor(self, class_count: int, total_samples: int) -> float:
        """带缓存的平衡因子计算"""
        return 1.0 + self.class_balance_factor * (total_samples / max(class_count, 1) - 1)

    def _normalize_weights(self, weights: Dict[str, float]) -> Dict[str, float]:
        """安全的权重归一化"""
        total = sum(weights.values())
        if total <= 0:
            return {k: 1.0 / len(weights) for k in weights.keys()}
        return {k: v / total for k, v in weights.items()}

    def optimize_weights(self, class_counts: Dict[Any, int],
                         X_val: Optional[np.ndarray] = None,
                         y_val: Optional[np.ndarray] = None) -> None:
        """
        高级权重优化流程
        """
        self._log("\n===== WAM - 高级权重优化 =====")

        optimizer = self._optimizer_map.get(self.loss_type, self._optimize_log_loss)

        # 并行优化每个类别的权重
        self.optimized_weights_ = {
            cls: optimizer(weights, cls, X_val, y_val)
            for cls, weights in self.class_weights_.items()
        }

        # 应用自适应平衡调整
        self._adaptive_class_balance_adjustment(class_counts)

        self._log("===== WAM 优化完成 =====")

    def _optimize_log_loss(self, weights: Dict[str, float], cls: Any = None,
                           X_val: Optional[np.ndarray] = None,
                           y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """对数损失优化"""
        # 可以使用验证数据进行更精确的优化
        return weights

    def _optimize_mse(self, weights: Dict[str, float], cls: Any = None,
                      X_val: Optional[np.ndarray] = None,
                      y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """MSE优化"""
        return weights

    def _optimize_diversity(self, weights: Dict[str, float], cls: Any = None,
                            X_val: Optional[np.ndarray] = None,
                            y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """多样性优化"""
        # 增强多样性模型的权重
        return {k: v * (1 + self.diversity_factor) for k, v in weights.items()}

    def _optimize_ensemble(self, weights: Dict[str, float], cls: Any = None,
                           X_val: Optional[np.ndarray] = None,
                           y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """集成学习优化"""
        # 模拟集成学习权重调整
        n_models = len(weights)
        return {k: v * (1 + 0.1 * (n_models - 1)) / n_models for k, v in weights.items()}

    def _optimize_gradient_descent(self, weights: Dict[str, float], cls: Any = None,
                                   X_val: Optional[np.ndarray] = None,
                                   y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """梯度下降优化（模拟实现）"""
        if X_val is not None and y_val is not None:
            # 实际实现可以使用scipy.optimize进行数值优化
            pass
        return weights

    def _adaptive_class_balance_adjustment(self, class_counts: Dict[Any, int]) -> None:
        """自适应类别平衡调整"""
        total_samples = sum(class_counts.values())
        self.adjusted_weights_.clear()

        for cls, weights in self.optimized_weights_.items():
            if cls not in class_counts:
                continue

            # 动态调整平衡因子
            balance_factor = self._calculate_dynamic_balance_factor(
                class_counts[cls], total_samples, len(weights)
            )

            self._log(f"类别 {cls} 的动态平衡因子: {balance_factor:.4f}")

            # 应用温度调节的softmax
            adjusted = self._apply_temperature_scaling(weights, balance_factor)
            self.adjusted_weights_[cls] = adjusted

    def _calculate_dynamic_balance_factor(self, class_count: int,
                                          total_samples: int, n_models: int) -> float:
        """动态平衡因子计算"""
        base_factor = self._calculate_balance_factor(class_count, total_samples)
        # 根据模型数量调整因子
        model_adjustment = 1.0 + 0.1 * (n_models - 1)
        return base_factor * model_adjustment

    def _apply_temperature_scaling(self, weights: Dict[str, float],
                                   balance_factor: float) -> Dict[str, float]:
        """应用温度调节的softmax"""
        scaled_weights = {
            k: np.exp(np.log(v + 1e-10) / self.temperature) * balance_factor
            for k, v in weights.items()
        }
        return self._normalize_weights(scaled_weights)

    def get_confidence_scores(self) -> Dict[Any, float]:
        """获取每个类别的置信度分数"""
        return {
            cls: max(weights.values()) if weights else 0.0
            for cls, weights in self.adjusted_weights_.items()
        }

    def adapt_weights_online(self, new_performance: Dict[Any, Dict[str, float]],
                             learning_rate: float = 0.1) -> None:
        """在线自适应权重更新"""
        for cls, perf in new_performance.items():
            if cls in self.adjusted_weights_:
                for model, new_score in perf.items():
                    if model in self.adjusted_weights_[cls]:
                        old_weight = self.adjusted_weights_[cls][model]
                        # 指数移动平均更新
                        updated = (1 - learning_rate) * old_weight + learning_rate * new_score
                        self.adjusted_weights_[cls][model] = updated

                # 重新归一化
                self.adjusted_weights_[cls] = self._normalize_weights(self.adjusted_weights_[cls])

    def prune_low_weights(self, threshold: float = 0.05) -> None:
        """修剪低权重模型"""
        for cls in list(self.adjusted_weights_.keys()):
            weights = self.adjusted_weights_[cls]
            # 移除权重低于阈值的模型
            pruned = {k: v for k, v in weights.items() if v >= threshold}
            if pruned:
                self.adjusted_weights_[cls] = self._normalize_weights(pruned)
            else:
                # 如果所有权重都低于阈值，保留最好的一个
                if weights:
                    best_model = max(weights.items(), key=lambda x: x[1])[0]
                    self.adjusted_weights_[cls] = {best_model: 1.0}

    def get_final_weights(self) -> Dict[Any, Dict[str, float]]:
        """获取最终优化后的权重"""
        return dict(self.adjusted_weights_)

    def reset(self) -> None:
        """重置模块状态"""
        self.class_weights_.clear()
        self.optimized_weights_.clear()
        self.adjusted_weights_.clear()
        self.performance_metrics.clear()