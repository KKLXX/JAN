from sklearn.base import clone
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional, Union
import time
from sklearn.utils import shuffle
import multiprocessing as mp
from contextlib import contextmanager


class CooperativeTrainingModule:
    """
    协同训练模块 (Cooperative Training Module, CTM)
    负责并行训练基础模型、处理预测结果并提供模型评估指标
    """

    def __init__(self,
                 logger=None,
                 n_jobs: int = -1,
                 random_state: Optional[int] = 42,
                 pseudo_proba_smoothing: float = 1e-6):
        """
        初始化协同训练模块

        Args:
            logger: 日志记录器
            n_jobs: 并行训练的进程数，-1表示使用所有可用CPU
            random_state: 随机种子，保证结果可复现
            pseudo_proba_smoothing: 伪概率平滑系数
        """
        self.logger = logger
        self.n_jobs = n_jobs if n_jobs != 0 else 1
        self.random_state = random_state
        self.pseudo_proba_smoothing = pseudo_proba_smoothing

        # 模型状态管理
        self.supports_proba_: Dict[str, bool] = {}
        self.models_: Dict[str, Any] = {}
        self.failed_models: List[str] = []
        self.non_proba_model_preds_: Dict[str, Dict[str, np.ndarray]] = {}
        self.model_metrics_: Dict[str, Dict[str, float]] = {}  # 新增：模型评估指标
        self.train_metadata_: Dict[str, Any] = {}  # 训练元数据

    def _log(self, message: str, level: str = 'info') -> None:
        """统一日志处理方法，支持更多日志级别"""
        log_levels = ['debug', 'info', 'warning', 'error', 'critical']
        if level not in log_levels:
            raise ValueError(f"日志级别必须是{log_levels}中的一种")

        if self.logger:
            log_method = getattr(self.logger, level, self.logger.info)
            log_method(message)
        else:
            print(f"[{level.upper()}] {time.strftime('%Y-%m-%d %H:%M:%S')} - {message}")

    @contextmanager
    def _timer(self, model_name: str) -> None:
        """计时上下文管理器，用于记录模型训练时间"""
        start_time = time.time()
        yield
        elapsed = time.time() - start_time
        self.train_metadata_[model_name] = {
            'training_time': elapsed,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        self._log(f"模型 {model_name} 训练耗时: {elapsed:.2f}秒", level='debug')

    def _calculate_metrics(self,
                           y_true: np.ndarray,
                           y_pred: np.ndarray,
                           y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
        """计算模型评估指标"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }

        if y_proba is not None:
            from sklearn.metrics import log_loss
            metrics['log_loss'] = log_loss(y_true, y_proba)

        return metrics

    def _train_single_model(self,
                            model_name: str,
                            model: Any,
                            data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[Any, int]]) -> \
    Tuple[Any, Dict[str, Any], Optional[Dict[str, np.ndarray]]]:
        """训练单个模型的内部方法，用于并行处理"""
        X_train, y_train, X_val, X_scaled, y_full, class_to_idx_ = data

        try:
            # 训练验证用模型
            val_model = clone(model).fit(X_train, y_train)
            # 训练最终模型（使用全量数据）
            final_model = clone(model).fit(X_scaled, y_full)

            # 预测与概率处理
            supports_proba = hasattr(val_model, 'predict_proba')
            val_preds = val_model.predict(X_val)

            if supports_proba:
                val_proba = val_model.predict_proba(X_val)
                non_proba_data = None
            else:
                # 生成更稳健的伪概率
                n_classes = len(class_to_idx_)
                pseudo_proba = np.zeros((len(val_preds), n_classes))

                for i, cls in enumerate(val_preds):
                    if cls not in class_to_idx_:
                        # 使用训练数据中最常见的类别作为默认
                        default_cls = np.bincount(y_train).argmax()
                        cls = default_cls
                    cls_idx = class_to_idx_[cls]
                    pseudo_proba[i, cls_idx] = 1.0

                # 改进的平滑处理
                pseudo_proba = (pseudo_proba + self.pseudo_proba_smoothing) / \
                               (1 + n_classes * self.pseudo_proba_smoothing)
                val_proba = pseudo_proba

                # 保存非概率模型的预测数据
                non_proba_data = {
                    'train': val_model.predict(X_train),
                    'val': val_preds,
                    'train_labels': y_train
                }

            # 计算评估指标
            metrics = self._calculate_metrics(
                y_true=y_train,
                y_pred=val_model.predict(X_train),
                y_proba=val_model.predict_proba(X_train) if supports_proba else None
            )

            return final_model, {
                'val_proba': val_proba,
                'supports_proba': supports_proba,
                'metrics': metrics
            }, non_proba_data

        except Exception as e:
            raise RuntimeError(f"模型训练失败: {str(e)}") from e

    def train(self,
              base_models: Dict[str, Any],
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: np.ndarray,
              X_scaled: np.ndarray,
              y_full: np.ndarray,
              class_to_idx_: Dict[Any, int],
              shuffle_train: bool = True) -> Dict[str, np.ndarray]:
        """
        协同训练所有基础模型（支持并行训练）

        Args:
            base_models: 基础模型字典
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            X_scaled: 全量标准化特征
            y_full: 全量标签
            class_to_idx_: 类别到索引的映射
            shuffle_train: 是否在训练前打乱训练数据

        Returns:
            验证集上的概率预测结果字典
        """
        self._log("\n===== 协同训练模块 (CTM) 启动 =====")
        start_time = time.time()

        # 数据预处理与验证
        if not isinstance(base_models, dict) or len(base_models) == 0:
            raise ValueError("基础模型必须是非空字典")

        # 打乱训练数据（可选）
        if shuffle_train and self.random_state is not None:
            X_train, y_train = shuffle(X_train, y_train, random_state=self.random_state)

        # 过滤已失败的模型
        valid_model_names = [name for name in base_models.keys() if name not in self.failed_models]
        if not valid_model_names:
            raise RuntimeError("没有可用的基础模型进行训练")

        self._log(f"开始训练 {len(valid_model_names)} 个模型，并行进程数: {self.n_jobs}")

        # 准备训练数据元组（用于并行传递）
        train_data = (X_train, y_train, X_val, X_scaled, y_full, class_to_idx_)

        # 并行训练模型
        val_probabilities = {}
        results = []

        try:
            with mp.Pool(processes=self.n_jobs) as pool:
                # 提交所有训练任务
                tasks = []
                for name in valid_model_names:
                    tasks.append(pool.apply_async(
                        self._train_single_model,
                        args=(name, base_models[name], train_data)
                    ))

                # 处理训练结果
                for idx, task in enumerate(tasks):
                    name = valid_model_names[idx]
                    try:
                        with self._timer(name):
                            final_model, result_data, non_proba_data = task.get(timeout=3600)  # 1小时超时

                        # 保存模型结果
                        self.models_[name] = final_model
                        self.supports_proba_[name] = result_data['supports_proba']
                        val_probabilities[name] = result_data['val_proba']
                        self.model_metrics_[name] = result_data['metrics']

                        if non_proba_data is not None:
                            self.non_proba_model_preds_[name] = non_proba_data

                        self._log(
                            f"模型 {name} 训练完成 | 准确率: {result_data['metrics']['accuracy']:.4f} | "
                            f"F1分数: {result_data['metrics']['f1']:.4f}"
                        )

                    except Exception as e:
                        error_msg = f"模型 {name} 训练失败: {str(e)}，已跳过"
                        self._log(error_msg, level='error')
                        self.failed_models.append(name)

        except Exception as e:
            self._log(f"并行训练框架出错: {str(e)}，将尝试串行训练", level='warning')
            # 回退到串行训练
            for name in valid_model_names:
                try:
                    with self._timer(name):
                        final_model, result_data, non_proba_data = self._train_single_model(
                            name, base_models[name], train_data
                        )

                    self.models_[name] = final_model
                    self.supports_proba_[name] = result_data['supports_proba']
                    val_probabilities[name] = result_data['val_proba']
                    self.model_metrics_[name] = result_data['metrics']

                    if non_proba_data is not None:
                        self.non_proba_model_preds_[name] = non_proba_data

                    self._log(
                        f"模型 {name} 训练完成 | 准确率: {result_data['metrics']['accuracy']:.4f} | "
                        f"F1分数: {result_data['metrics']['f1']:.4f}"
                    )

                except Exception as e:
                    error_msg = f"模型 {name} 训练失败: {str(e)}，已跳过"
                    self._log(error_msg, level='error')
                    self.failed_models.append(name)

        # 训练总结
        total_time = time.time() - start_time
        self._log(
            f"===== 协同训练模块 (CTM) 完成 ====="
            f"\n成功训练: {len(self.models_)} 个模型"
            f"\n训练失败: {len(self.failed_models)} 个模型"
            f"\n总耗时: {total_time:.2f}秒"
        )

        return val_probabilities

    def get_model_performance(self) -> Dict[str, Dict[str, float]]:
        """获取所有模型的性能指标"""
        return self.model_metrics_

    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练总体摘要信息"""
        return {
            'total_models': len(self.models_) + len(self.failed_models),
            'successful_models': len(self.models_),
            'failed_models': self.failed_models,
            'model_metadata': self.train_metadata_
        }