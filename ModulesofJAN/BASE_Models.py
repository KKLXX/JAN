# 导入必要的机器学习库
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from xgboost import XGBClassifier
from tabpfn import TabPFNClassifier

# 定义基础模型字典，包含各类预配置的机器学习模型
BASE_MODELS = {
    # ================= 线性模型 (Linear Models) =================
    "LogisticRegression": LogisticRegression(
        C=0.001,
        class_weight="balanced",
        l1_ratio=0.1,
        penalty="l2",
        solver="saga",
        max_iter=2000,
        random_state=42
    ),
    "RidgeClassifier": RidgeClassifier(
        random_state=42,
        alpha=0.5,
        solver='sag',
        max_iter=1000
    ),
    "SGDClassifier": SGDClassifier(
        alpha=0.1,
        class_weight="balanced",
        eta0=0.001,
        l1_ratio=0.5,
        learning_rate="invscaling",
        loss="perceptron",
        penalty="elasticnet",
        max_iter=2000,
        random_state=42
    ),

    # ================= 树模型 (Tree-Based Models) =================
    "DecisionTree": DecisionTreeClassifier(
        max_depth=5,  # 限制树深度（原可能未限制）
        min_samples_split=20,  # 增大分裂所需最小样本数
        min_samples_leaf=10,  # 增大叶节点最小样本数
        max_features='sqrt',  # 限制每次分裂可选特征数
        random_state=42,
        class_weight='balanced'  # 平衡类别权重（尤其样本不平衡时）
    ),
    "ExtraTree": ExtraTreeClassifier(
        class_weight=None,
        criterion="gini",
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=2,
        min_samples_split=5,
        random_state=42,
        splitter="best"
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=50,  # 减少树数量（原可能100+）
        max_depth=8,  # 限制单树深度
        min_samples_split=15,
        min_samples_leaf=5,
        max_features='sqrt',  # 随机选择特征子集
        bootstrap=True,  # 保持bootstrap采样增强随机性
        oob_score=True,  # 用袋外数据评估，避免过拟合
        random_state=42,
        class_weight='balanced_subsample'  # 每个样本集都平衡权重
    ),
    "ExtraTrees": ExtraTreesClassifier(
        bootstrap=True,
        class_weight="balanced",
        criterion="entropy",
        max_depth=None,
        max_features=0.5,
        max_samples=0.8,
        min_samples_split=15,
        n_estimators=50,
        n_jobs=-1,
        random_state=42
    ),

    # ================= 支持向量机 (SVM) =================
    "SVM_rbf": SVC(
        C=1,
        class_weight="balanced",
        coef0=0.0,
        degree=2,
        gamma=0.01,
        kernel="rbf",
        shrinking=True,
        probability=True,
        random_state=42
    ),
    "SVM_linear": LinearSVC(
        C=0.1,
        class_weight=None,
        dual=False,
        fit_intercept=False,
        loss="squared_hinge",
        multi_class="crammer_singer",
        penalty="l1",
        max_iter=20000,
        random_state=42
    ),
    "SVM_sigmoid": SVC(
        C=0.5,
        class_weight=None,
        coef0=1.0,
        degree=3,
        gamma="scale",
        kernel="sigmoid",
        shrinking=False,
        probability=True,
        random_state=42
    ),

    # ================= 近邻模型 (Nearest Neighbors) =================
    "KNN": KNeighborsClassifier(
        algorithm="auto",
        leaf_size=10,
        metric="minkowski",
        n_neighbors=9,
        p=3,
        weights="uniform",
        n_jobs=-1
    ),
    "NearestCentroid": NearestCentroid(
        metric="manhattan",
        shrink_threshold=0.7
    ),
    # "DBscan_Classifier": Pipeline([
    #     ('scaler', StandardScaler()),  # 保持特征标准化（与KNN一致）
    #     ('cluster', DBSCAN(
    #         eps=0.5,  # 类似RadiusNeighbors的radius，可通过近邻分析确定
    #         min_samples=5,  # 形成密集区域的最小样本数（核心点判定）
    #         metric='minkowski',  # 与KNN相同的距离度量（默认欧氏距离p=2）
    #         p=2,  # 欧氏距离（与KNN保持一致）
    #         n_jobs=-1,  # 并行计算加速
    #         leaf_size=30  # 与KNN相同的叶子大小，优化距离计算
    #     ))
    # ]),

    # ================= 提升模型 (Boosting Models) =================
    "GradientBoosting": GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=7,
        max_features="sqrt",
        min_samples_leaf=1,
        min_samples_split=5,
        n_estimators=50,
        subsample=0.8,
        random_state=42
    ),
    "AdaBoost": AdaBoostClassifier(
        n_estimators=50,  # 减少迭代次数（原可能100+）
        learning_rate=0.05,  # 降低学习率，减缓过拟合
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=80,  # 减少树数量
        max_depth=4,  # 限制树深度
        learning_rate=0.1,
        subsample=0.8,  # 样本采样率（随机选80%样本训练）
        colsample_bytree=0.8,  # 特征采样率
        reg_alpha=0.5,  # L1正则化
        reg_lambda=1.0,  # L2正则化
        gamma=0.2,  # 分裂所需最小损失减少量
        scale_pos_weight=1.0,  # 类别平衡权重（根据数据调整）
        random_state=42
    ),

    # ================= 神经网络 (Neural Networks) =================
    "MLP_100": MLPClassifier(
        activation="relu",
        alpha=0.08,  # L2正则化
        batch_size=64,
        hidden_layer_sizes=(50, 50),  # 减小网络规模（原可能更大）
        learning_rate="adaptive",
        learning_rate_init=0.01,
        max_iter=800,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=15,
        random_state=42
    ),
    "MLP_200": MLPClassifier(
        activation="relu",
        alpha=0.1,  # 增大L2正则化系数（原0.05）
        batch_size=128,  # 增大批次，降低噪声敏感性
        hidden_layer_sizes=(100, 100),  # 保持规模但增强正则化
        learning_rate="adaptive",
        learning_rate_init=0.005,  # 降低初始学习率
        max_iter=1000,  # 减少迭代次数（原1500）
        early_stopping=True,  # 早停机制（关键！）
        validation_fraction=0.2,  # 20%数据作为验证集
        n_iter_no_change=20,  # 20轮无提升则停止
        random_state=42
    ),
    "MLP_400": MLPClassifier(  # 更大规模的MLP模型
        activation="relu",
        alpha=0.03,  # 适中的正则化强度
        batch_size=128,  # 更大的批次大小加速训练
        hidden_layer_sizes=(200, 200),  # 2层，每层200个神经元（总计400）
        learning_rate="adaptive",
        learning_rate_init=0.005,  # 较小的初始学习率
        momentum=0.95,
        solver="adam",  # 适合大规模数据的优化器
        max_iter=2000,  # 更多迭代次数确保收敛
        early_stopping=True,  # 早停机制防止过拟合
        validation_fraction=0.1,  # 10%数据作为验证集
        random_state=42
    ),

    # ================= 朴素贝叶斯 (Naive Bayes) =================
    "GaussianNB": GaussianNB(
        var_smoothing=1e-10
    ),
    "BernoulliNB": BernoulliNB(
        alpha=5,
        binarize=0.25,
        class_prior=[0.4, 0.6],
        fit_prior=True
    ),
    "MultinomialNB": Pipeline([
        ('scaler', MinMaxScaler(feature_range=(0, 1))),  # 将特征缩放到0-1范围
        ('classifier', MultinomialNB(
            alpha=2.0,
            class_prior=None,
            fit_prior=True
        ))
    ]),

    # ================= 判别分析 (Discriminant Analysis) =================
    # "LinearDiscriminant": LinearDiscriminantAnalysis(
    #     n_components=None,
    #     priors=[0.3, 0.7],
    #     shrinkage=0.99,
    #     solver="lsqr"
    # ),
    # "QuadraticDiscriminant": QuadraticDiscriminantAnalysis(
    #     priors=[0.5, 0.5],
    #     reg_param=0.1,
    #     store_covariance=True,
    #     tol=1e-4
    # ),
    "TabPFN": TabPFNClassifier(
        device='cpu',  # 可指定'cuda'（需CUDA环境），默认也会自动判断
        ignore_pretraining_limits=True
    )
}

# 用法
# from base_models import BASE_MODELS
#
# # 例如使用随机森林模型
# model = BASE_MODELS["RandomForest"]
# # 训练模型
# model.fit(X_train, y_train)
# # 预测
# predictions = model.predict(X_test)
