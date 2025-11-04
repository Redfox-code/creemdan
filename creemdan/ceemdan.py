import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import optuna  # 贝叶斯优化库
from scipy.signal import stft, hilbert
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
from joblib import Parallel, delayed  # 用于信号处理并行


# ====================== 1. CEEMDAN分解实现（核心替换VMD）======================
def ceemdan(signal, noise_std=0.2, num_trials=100, max_imf=None, tol=1e-6):
    """
    自适应噪声完备集合经验模态分解（CEEMDAN）
    专为轴承故障诊断优化：增强冲击特征提取，抑制噪声
    """
    signal = np.array(signal, dtype=np.float64).flatten()
    N = len(signal)
    max_imf = max_imf or int(np.log2(N))  # 自动计算最大IMF数量

    # 生成高斯白噪声集合
    noise_amplitude = noise_std * np.std(signal)
    noises = [np.random.normal(0, noise_amplitude, N) for _ in range(num_trials)]

    # 初始化残留项和IMF
    residual = signal.copy()
    imfs = []

    for imf_idx in range(max_imf):
        # 对每个噪声样本，执行EMD分解获取第1个IMF
        trial_imfs = []
        for noise in noises:
            noisy_signal = residual + noise
            imf = _emd_single_imf(noisy_signal, tol)
            trial_imfs.append(imf)

        # 集合平均获取当前IMF
        current_imf = np.mean(trial_imfs, axis=0)
        imfs.append(current_imf)

        # 更新残留项
        residual -= current_imf

        # 终止条件：残留项为单调函数或达到最大IMF数
        if _is_monotonic(residual) or len(imfs) >= max_imf:
            break

    return np.array(imfs)


def _emd_single_imf(signal, tol=1e-6):
    """辅助函数：EMD分解提取单个IMF（筛选过程）"""
    s = signal.copy()
    iter_count = 0
    max_iter = 10  # 最大筛选迭代次数

    while True:
        # 计算上下包络
        upper_env = _get_envelope(s, 'upper')
        lower_env = _get_envelope(s, 'lower')
        mean_env = (upper_env + lower_env) / 2

        # 更新信号
        s_new = s - mean_env

        # 收敛判断
        if np.mean(np.abs(mean_env)) < tol and _check_imf_conditions(s_new, upper_env, lower_env):
            return s_new

        s = s_new
        iter_count += 1
        if iter_count >= max_iter:
            return s_new  # 达到最大迭代次数，强制返回


def _get_envelope(signal, mode='upper'):
    """计算信号的上下包络（基于极值点插值）"""
    # 找到极值点
    peaks = np.where((signal[1:-1] > signal[:-2]) & (signal[1:-1] > signal[2:]))[0] + 1
    troughs = np.where((signal[1:-1] < signal[:-2]) & (signal[1:-1] < signal[2:]))[0] + 1

    if mode == 'upper':
        extrema = peaks
    else:
        extrema = troughs

    # 处理边界
    if len(extrema) == 0:
        return np.zeros_like(signal)
    extrema = np.concatenate([[0], extrema, [len(signal) - 1]])
    values = signal[extrema]

    # 线性插值获取包络
    x = np.arange(len(signal))
    envelope = np.interp(x, extrema, values)
    return envelope


def _check_imf_conditions(imf, upper_env, lower_env):
    """检查IMF是否满足本征模态函数条件"""
    # 1. 极值点数量与过零点数量相差不超过1
    zeros = np.where(np.diff(np.sign(imf)))[0]
    peaks = np.where((imf[1:-1] > imf[:-2]) & (imf[1:-1] > imf[2:]))[0] + 1
    if abs(len(zeros) - len(peaks)) > 1:
        return False

    # 2. 包络均值接近0
    if np.mean(np.abs((upper_env + lower_env) / 2)) > 1e-5:
        return False

    return True


def _is_monotonic(signal):
    """判断信号是否为单调函数"""
    return np.all(np.diff(signal) >= 0) or np.all(np.diff(signal) <= 0)


def ceemdan_decomposition(signal, noise_std=0.2, num_trials=100, max_imf=None, tol=1e-6):
    """CEEMDAN分解接口（与原有VMD函数参数格式对齐）"""
    return ceemdan(signal, noise_std, num_trials, max_imf, tol)


# ====================== 2. 其他原有模块（保持不变，除特别标注外）======================
def extract_fault_code(col_name):
    """从列名中提取故障标识符"""
    match = re.match(r'^([A-Za-z]+[\d@]*|\d+)', col_name)
    if match:
        return match.group(1)
    else:
        raise ValueError(f"无法从列名 '{col_name}' 中提取故障标识符！")


def extract_freq_features(Zxx, freqs, sr=12000):
    """STFT特征提取器（新增轴承故障敏感特征）"""
    magnitude = np.abs(Zxx)
    avg_spec = np.mean(magnitude, axis=1)

    # 峰值频率检测
    peak_idx = np.argmax(avg_spec)
    peak_freq = freqs[peak_idx]

    # 动态频带划分
    freq_resolution = freqs[1] - freqs[0] if len(freqs) > 1 else 1
    band1 = (freqs <= 3 * freq_resolution)
    band2 = (freqs > 3 * freq_resolution) & (freqs <= 10 * freq_resolution)
    band3 = (freqs > 10 * freq_resolution)

    # 能量计算
    total_energy = np.sum(avg_spec ** 2) + 1e-8
    e_band1 = np.sum(avg_spec[band1] ** 2) / total_energy
    e_band2 = np.sum(avg_spec[band2] ** 2) / total_energy
    e_band3 = np.sum(avg_spec[band3] ** 2) / total_energy

    # 统计特征
    centroid = np.sum(freqs * avg_spec) / (np.sum(avg_spec) + 1e-8)
    skewness = np.mean((avg_spec - np.mean(avg_spec)) ** 3 / (np.std(avg_spec) ** 3 + 1e-8))

    # 新增：轴承故障敏感特征
    # impulse_factor = np.max(avg_spec) / (np.mean(avg_spec) + 1e-8)  # 冲击因子
    # crest_factor = np.max(avg_spec) / (np.sqrt(np.mean(avg_spec ** 2)) + 1e-8)  # 峰值因子

    return [peak_freq, e_band1, e_band2, e_band3, centroid, skewness]


def segment_signal(signal, window_size=1024, overlap=0.5):
    """鲁棒信号分段器"""
    step = int(window_size * (1 - overlap))
    n_segments = max(0, (len(signal) - window_size) // step + 1)

    # 短信号处理
    if n_segments == 0:
        pad_after = max(0, window_size - len(signal))
        padded = np.pad(signal, (0, pad_after), mode='edge')
        return [padded]

    # 生成分段
    segments = []
    for i in range(n_segments):
        start = i * step
        end = start + window_size
        segments.append(signal[start:end])

    # 处理尾部残余信号
    residual = signal[n_segments * step:]
    if len(residual) > 0:
        padded_residual = np.pad(residual, (0, window_size - len(residual)), mode='edge')
        segments.append(padded_residual)

    return segments


def process_single_segment(seg, config, ceemdan_params):
    """处理单个信号段（替换为CEEMDAN）"""
    # 确保信号长度
    if len(seg) < config['nperseg']:
        seg = np.pad(seg, (0, config['nperseg'] - len(seg)), mode='edge')

    # 去趋势化
    seg = seg - np.mean(seg)

    # CEEMDAN分解（核心替换）
    imfs = ceemdan_decomposition(
        seg,
        noise_std=ceemdan_params.get('noise_std', 0.2),
        num_trials=ceemdan_params.get('num_trials', 10),
        max_imf=ceemdan_params.get('max_imf', None),
        tol=ceemdan_params.get('tol', 1e-6)
    )

    # 提取每个IMF的特征
    mode_features = []
    for imf in imfs:
        freqs, _, Zxx = stft(
            imf,
            fs=config['sample_rate'],
            nperseg=config['nperseg'],
            noverlap=config['noverlap']
        )
        imf_feat = extract_freq_features(Zxx, freqs, sr=config['sample_rate'])
        mode_features.append(imf_feat)

    # 融合特征
    return np.mean(mode_features, axis=0) if mode_features else None


class LabelManager:
    """智能标签管理系统（保持不变）"""

    def __init__(self):
        self.code_to_label = {}
        self.label_to_code = {}
        self.test_mapping = {}
        self.next_label = 0

    def add_code(self, fault_code):
        if fault_code not in self.code_to_label:
            self.code_to_label[fault_code] = self.next_label
            self.label_to_code[self.next_label] = fault_code
            self.next_label += 1

    def build_test_mapping(self, test_columns):
        sorted_codes = sorted(self.code_to_label.keys())
        self.test_mapping = {str(i + 1): code for i, code in enumerate(sorted_codes)}

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'code_map': self.code_to_label,
            'test_map': self.test_mapping
        }, path)

    @classmethod
    def load(cls, path):
        data = joblib.load(path)
        manager = cls()
        manager.code_to_label = data['code_map']
        manager.label_to_code = {v: k for k, v in data['code_map'].items()}
        manager.test_mapping = data['test_map']
        manager.next_label = len(data['code_map'])
        return manager


class DataProcessor:
    """数据处理管道（修复测试集label列问题）"""

    def __init__(self, config, n_jobs=-1):
        self.config = config
        self.scaler = None
        self.n_jobs = n_jobs

    def _merge_train_data(self, file_list):
        dfs = []
        for file in file_list:
            df = pd.read_csv(file)
            df.columns = [extract_fault_code(col) for col in df.columns]
            dfs.append(df)
        merged = pd.concat(dfs, axis=0, ignore_index=True)
        return merged

    def process(self, input_files, output_path, is_train=True, label_manager=None, vmd_params=None):
        # 兼容CEEMDAN参数（参数名仍用vmd_params，实际传递CEEMDAN参数）
        current_params = vmd_params or self.config.get('ceemdan', {})

        # 数据加载
        if is_train:
            df = self._merge_train_data(input_files)
            label_manager = label_manager or LabelManager()
            for col in df.columns:
                label_manager.add_code(col)
            label_manager.build_test_mapping(df.columns)
        else:
            df = pd.read_csv(input_files)
            if not label_manager:
                raise ValueError("测试需要提供训练好的标签管理器")

        # 特征工程：仅训练集初始化labels列表，测试集不初始化
        features = []
        labels = [] if is_train else None  # 关键修改1：测试集labels设为None，不收集标签

        for col in df.columns:
            code = extract_fault_code(col)
            if not is_train:
                code = label_manager.test_mapping.get(col, code)  # 测试集仅映射故障码，不生成标签

            signal = df[col].dropna().values
            segments = segment_signal(
                signal,
                window_size=self.config['window_size'],
                overlap=self.config['overlap']
            )

            # 并行处理所有分段
            parallel_results = Parallel(n_jobs=self.n_jobs, verbose=10)(
                delayed(process_single_segment)(seg, self.config, current_params)
                for seg in segments
            )

            # 收集有效特征：仅训练集收集labels
            for feat in parallel_results:
                if feat is not None:
                    features.append(feat)
                    if is_train:  # 关键修改2：仅训练集添加标签到labels列表
                        labels.append(label_manager.code_to_label[code])

        # 构建数据集：仅训练集添加label列
        feature_cols = ['peak_freq', 'energy_low', 'energy_mid', 'energy_high',
                        'centroid', 'skewness']
        df_features = pd.DataFrame(features, columns=feature_cols)
        if is_train and labels:  # 关键修改3：仅训练集且labels非空时，才添加label列
            df_features['label'] = labels

        # 标准化（逻辑不变）
        if is_train:
            self.scaler = StandardScaler()
            df_features[feature_cols] = self.scaler.fit_transform(df_features[feature_cols])
            if output_path:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                joblib.dump(self.scaler, os.path.join(os.path.dirname(output_path), 'scaler.pkl'))
                label_manager.save(os.path.join(os.path.dirname(output_path), 'label_mapping.pkl'))
        else:
            if output_path:
                self.scaler = joblib.load(os.path.join(os.path.dirname(output_path), 'scaler.pkl'))
                df_features[feature_cols] = self.scaler.transform(df_features[feature_cols])

        # 保存结果（逻辑不变）
        if output_path:
            df_features.to_csv(output_path, index=False)
            print(f"处理完成 → {output_path}")
        return df_features


class CEEMDANBayesianOptimizer:
    """CEEMDAN参数贝叶斯优化器（替换VMD优化器）"""

    def __init__(self, config, train_files, label_manager=None, n_jobs=-1):
        self.config = config
        self.train_files = train_files
        self.label_manager = label_manager or LabelManager()
        self.processor = DataProcessor(config, n_jobs=n_jobs)
        self.study = None
        self.n_jobs = n_jobs

    def objective(self, trial):
        """CEEMDAN参数优化目标函数"""
        ceemdan_params = {
            'noise_std': trial.suggest_float('noise_std', 0.1, 0.3),  # 噪声标准差
            'num_trials': trial.suggest_int('num_trials', 50, 150),  # 集合次数
            'max_imf': trial.suggest_int('max_imf', 4, 6),  # IMF数量
            'tol': 1e-6
        }

        # 提取特征
        features = self.processor.process(
            input_files=self.train_files,
            output_path=None,
            is_train=True,
            label_manager=self.label_manager,
            vmd_params=ceemdan_params
        )

        # 评估特征质量
        X = features.iloc[:, :-1].values
        y = features['label'].values
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        clf = SVC(kernel='rbf', gamma='scale', random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)
        return accuracy_score(y_val, y_pred)

    def optimize(self, n_trials=5):
        print(f"开始CEEMDAN参数贝叶斯优化，共进行{n_trials}次试验，并行进程数: {self.n_jobs}")
        self.study = optuna.create_study(direction='maximize')
        self.study.optimize(
            self.objective,
            n_trials=n_trials,
            n_jobs=self.n_jobs,
            show_progress_bar=True
        )

        print(f"\n优化完成！最佳准确率: {self.study.best_value:.4f}")
        print(f"最佳CEEMDAN参数: {self.study.best_params}")
        return self.study.best_params

    def plot_param_importance(self, save_path=None):
        if not self.study:
            raise ValueError("请先运行optimize()进行参数优化")

        fig = optuna.visualization.plot_param_importances(self.study)
        fig.update_layout(title="CEEMDAN参数重要性（影响分类准确率）")
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # 保存为HTML文件（无需Kaleido和Chrome）
            fig.write_html(save_path)  # 替换原有的write_image
            print(f"参数重要性图已保存至: {save_path}")
        else:
            fig.show()

    def save_best_params(self, path):
        if not self.study:
            raise ValueError("请先运行optimize()进行参数优化")

        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.study.best_params, path)
        print(f"最佳CEEMDAN参数已保存至: {path}")


# ====================== 主执行流程 ======================
if __name__ == "__main__":
    # 基础配置（适配轴承数据）
    BASE_CONFIG = {
        'sample_rate': 12000,  # 轴承数据常用12kHz采样率
        'nperseg': 256,
        'noverlap': 128,
        'window_size': 1024,  # 更大窗口包含更多周期信息
        'overlap': 0.5,
        'ceemdan': {  # CEEMDAN默认参数
            'noise_std': 0.2,
            'num_trials': 10,
            'max_imf': 5,
            'tol': 1e-6
        }
    }

    # 数据路径
    train_files = [
        r'E:\\大创\\bearing_fault_diagnosis\\data\\data stft\\data_12k_1797_16c_0.csv',
        r'E:\\大创\\bearing_fault_diagnosis\\data\\data stft\\data_12k_1797_16c_1.csv',
        r'E:\\大创\\bearing_fault_diagnosis\\data\\data stft\\data_12k_1797_16c_2.csv',

    ]
    test_file = r'E:\大创\\bearing_fault_diagnosis\data\data stft\data_12k_1797_16c_test_domain.csv'
    output_dir = 'output_ceemdan'  # 新输出目录
    best_params_path = os.path.join(output_dir, 'best_ceemdan_params.pkl')
    importance_plot_path = os.path.join(output_dir, 'ceemdan_param_importance.png')

    # 并行配置（自动适配CPU核心）
    N_JOBS = max(1, os.cpu_count() - 2)
    print(f"使用并行进程数: {N_JOBS}")

    # 安装依赖（若缺失）
    try:
        import optuna
        from optuna.visualization import plot_param_importances
    except ImportError:
        print("正在安装optuna库...")
        import subprocess
        import sys

        subprocess.check_call([sys.executable, "-m", "pip", "install", "optuna"])
        import optuna
        from optuna.visualization import plot_param_importances

    # CEEMDAN参数贝叶斯优化
    print("===== 开始CEEMDAN参数贝叶斯优化 =====")
    tuner = CEEMDANBayesianOptimizer(
        BASE_CONFIG,
        train_files,
        n_jobs=N_JOBS
    )
    best_params = tuner.optimize(n_trials=5)  # CEEMDAN收敛更快，20次足够
    tuner.save_best_params(best_params_path)
    tuner.plot_param_importance(importance_plot_path)

    # 用最优参数处理数据
    print("\n===== 用最优参数处理数据 =====")
    best_params = joblib.load(best_params_path)
    best_params.update({'tol': 1e-6})

    processor = DataProcessor(BASE_CONFIG, n_jobs=N_JOBS)
    train_output = os.path.join(output_dir, 'train_features_ceemdan.csv')
    label_manager = LabelManager()
    train_result = processor.process(
        train_files,
        train_output,
        is_train=True,
        label_manager=label_manager,
        vmd_params=best_params
    )

    # 处理测试集
    test_output = os.path.join(output_dir, 'test_features_ceemdan.csv')
    label_manager = LabelManager.load(os.path.join(output_dir, 'label_mapping.pkl'))
    test_result = processor.process(
        test_file,
        test_output,
        is_train=False,
        label_manager=label_manager,
        vmd_params=best_params
    )

    # 可视化特征分布
    plt.figure(figsize=(16, 12))
    for idx, col in enumerate(train_result.columns[:-1]):
        plt.subplot(3, 3, idx + 1)
        plt.hist(train_result[col], bins=30, alpha=0.7, label='Train')
        plt.hist(test_result[col], bins=30, alpha=0.7, label='Test')
        plt.title(col)
        plt.legend()
    plt.suptitle("CEEMDAN+STFT特征分布对比（贝叶斯优化参数）")
    plt.tight_layout()
    plt.show()
