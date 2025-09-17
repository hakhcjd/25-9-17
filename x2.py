import numpy as np
import mindspore as ms
from mindspore import nn, ops, Tensor
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import pandas as pd
from datetime import datetime, timedelta
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.var_model import VAR
from scipy import linalg
import warnings
warnings.filterwarnings('ignore')

# 设置MindSpore上下文
ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU")
ms.set_seed(42)

class VARSpilloverAnalysis:
    """完整的VAR溢出效应分析实现"""
    
    def __init__(self, window_size=200, max_lag=5):
        self.window_size = window_size
        self.max_lag = max_lag
        self.n_vars = None
        self.optimal_lag = 1
        
    def load_and_preprocess_data(self, data_path):
        """加载和预处理数据"""
        # 读取Excel文件
        df = pd.read_excel(data_path)
        
        # 提取日期和数据
        dates = pd.to_datetime(df.iloc[:, 0])
        data = df.iloc[:, 1:].values
        
        # 移除周末数据
        weekday_mask = dates.dt.weekday < 5  # 周一到周五
        dates = dates[weekday_mask]
        data = data[weekday_mask, :]
        
        # 移除NaN值
        valid_mask = ~np.isnan(data).any(axis=1)
        dates = dates[valid_mask]
        data = data[valid_mask, :]
        
        # 计算收益率
        returns = np.diff(data, axis=0) / data[:-1, :] * 100
        
        self.dates = dates[1:]
        self.data = data
        self.returns = returns
        self.n_vars = returns.shape[1]
        
        print(f"数据加载完成: {returns.shape[0]} 个观测值, {self.n_vars} 个变量")
        return dates[1:], returns
    
    def adf_test(self, data):
        """ADF单位根检验"""
        results = []
        for i in range(data.shape[1]):
            result = adfuller(data[:, i])
            results.append(result[1] < 0.05)  # p值小于0.05表示平稳
        return results
    
    def select_var_lag(self, data):
        """选择VAR最优滞后阶数"""
        bic_values = []
        
        for lag in range(1, self.max_lag + 1):
            try:
                model = VAR(data)
                results = model.fit(lag)
                bic_values.append(results.bic)
            except:
                bic_values.append(np.inf)
        
        optimal_lag = np.argmin(bic_values) + 1
        print(f"BIC值: {bic_values}")
        print(f"最优滞后阶数: {optimal_lag}")
        
        self.optimal_lag = optimal_lag
        return optimal_lag
    
    def estimate_var_model(self, data, lag_order=None):
        """估计VAR模型"""
        if lag_order is None:
            lag_order = self.optimal_lag
        
        model = VAR(data)
        results = model.fit(lag_order)
        
        # 提取参数
        ar_coeffs = results.coefs
        residuals = results.resid
        covariance = np.cov(residuals.T)
        
        # 检查模型稳定性
        companion_matrix = self._build_companion_matrix(ar_coeffs)
        eigenvalues = np.linalg.eigvals(companion_matrix)
        is_stable = np.all(np.abs(eigenvalues) < 1)
        
        print(f"模型稳定性: {'稳定' if is_stable else '不稳定'}")
        print(f"特征根: {eigenvalues}")
        
        return results, ar_coeffs, covariance, is_stable
    
    def _build_companion_matrix(self, ar_coeffs):
        """构建伴随矩阵"""
        p, n, _ = ar_coeffs.shape
        companion = np.zeros((n * p, n * p))
        
        # 第一块
        companion[:n, :] = ar_coeffs.reshape(n, -1)
        
        # 单位矩阵块
        if p > 1:
            companion[n:, :-n] = np.eye(n * (p - 1))
        
        return companion
    
    def compute_gfevd(self, ar_coeffs, covariance, horizon=5):
        """计算广义FEVD"""
        n_vars = covariance.shape[0]
        p = ar_coeffs.shape[0]
        
        # 计算脉冲响应函数
        irf = self._compute_irf(ar_coeffs, horizon)
        
        # 计算FEVD
        gfevd = np.zeros((horizon + 1, n_vars, n_vars))
        
        for h in range(horizon + 1):
            for i in range(n_vars):
                denominator = 0
                for k in range(h + 1):
                    denominator += np.dot(irf[k][i, :], np.dot(covariance, irf[k][i, :]))
                
                for j in range(n_vars):
                    numerator = 0
                    for k in range(h + 1):
                        numerator += (np.dot(irf[k][i, j], np.sqrt(covariance[j, j]))) ** 2
                    
                    gfevd[h, i, j] = numerator / denominator if denominator != 0 else 0
        
        return gfevd
    
    def _compute_irf(self, ar_coeffs, horizon):
        """计算脉冲响应函数"""
        n_vars = ar_coeffs.shape[1]
        p = ar_coeffs.shape[0]
        
        # 初始化IRF
        irf = [np.eye(n_vars)]  # 第0期
        
        for h in range(1, horizon + 1):
            irf_h = np.zeros((n_vars, n_vars))
            for j in range(1, min(h, p) + 1):
                irf_h += np.dot(irf[h - j], ar_coeffs[j - 1])
            irf.append(irf_h)
        
        return irf
    
    def compute_spillover_indicators(self, gfevd_matrix):
        """计算溢出效应指标"""
        n_vars = gfevd_matrix.shape[0]
        
        # 标准化FEVD矩阵（每行和为1）
        row_sums = gfevd_matrix.sum(axis=1, keepdims=True)
        normalized_gfevd = gfevd_matrix / row_sums
        
        # 计算方向性溢出
        from_spillover = np.zeros(n_vars)
        to_spillover = np.zeros(n_vars)
        net_spillover = np.zeros(n_vars)
        
        for j in range(n_vars):
            to_spillover[j] = normalized_gfevd[:, j].sum() - normalized_gfevd[j, j]
            from_spillover[j] = normalized_gfevd[j, :].sum() - normalized_gfevd[j, j]
            net_spillover[j] = to_spillover[j] - from_spillover[j]
        
        # 计算总溢出指数
        total_spillover = (normalized_gfevd.sum() - np.trace(normalized_gfevd)) / n_vars
        
        return total_spillover, from_spillover, to_spillover, net_spillover, normalized_gfevd
    
    def rolling_window_analysis(self, data, dates):
        """滚动窗口分析"""
        n_windows = len(data) - self.window_size
        windows = []
        
        # 创建滚动窗口
        for i in range(n_windows):
            window_data = data[i:i + self.window_size, :]
            windows.append(window_data)
        
        # 存储结果
        results = {
            'total_spillovers': [],
            'from_spillovers': [],
            'to_spillovers': [],
            'net_spillovers': [],
            'gfevd_matrices': [],
            'ar_coeffs': [],
            'covariances': []
        }
        
        print(f"开始滚动窗口分析，共 {n_windows} 个窗口...")
        
        for i, window in enumerate(windows):
            if (i + 1) % 50 == 0:
                print(f"处理第 {i + 1}/{n_windows} 个窗口")
            
            try:
                # 估计VAR模型
                _, ar_coeffs, covariance, _ = self.estimate_var_model(window, self.optimal_lag)
                
                # 计算GFEVD
                gfevd = self.compute_gfevd(ar_coeffs, covariance, horizon=5)
                gfevd_5 = gfevd[5]  # 第5期
                
                # 计算溢出指标
                total_spillover, from_spillover, to_spillover, net_spillover, normalized_gfevd = \
                    self.compute_spillover_indicators(gfevd_5)
                
                # 存储结果
                results['total_spillovers'].append(total_spillover)
                results['from_spillovers'].append(from_spillover)
                results['to_spillovers'].append(to_spillover)
                results['net_spillovers'].append(net_spillover)
                results['gfevd_matrices'].append(normalized_gfevd)
                results['ar_coeffs'].append(ar_coeffs)
                results['covariances'].append(covariance)
                
            except Exception as e:
                print(f"窗口 {i + 1} 处理失败: {e}")
                # 使用前一个窗口的结果填充
                if i > 0:
                    results['total_spillovers'].append(results['total_spillovers'][-1])
                    results['from_spillovers'].append(results['from_spillovers'][-1])
                    results['to_spillovers'].append(results['to_spillovers'][-1])
                    results['net_spillovers'].append(results['net_spillovers'][-1])
                    results['gfevd_matrices'].append(results['gfevd_matrices'][-1])
                else:
                    # 第一个窗口失败，使用零值
                    results['total_spillovers'].append(0)
                    results['from_spillovers'].append(np.zeros(self.n_vars))
                    results['to_spillovers'].append(np.zeros(self.n_vars))
                    results['net_spillovers'].append(np.zeros(self.n_vars))
                    results['gfevd_matrices'].append(np.eye(self.n_vars))
        
        # 转换为numpy数组
        for key in results:
            if key != 'dates':
                results[key] = np.array(results[key])
        
        results['dates'] = dates[self.window_size:]
        
        return results
    
    def plot_results(self, results, variable_names=None):
        """绘制结果图表"""
        if variable_names is None:
            variable_names = [f'变量{i+1}' for i in range(self.n_vars)]
        
        dates = results['dates']
        total_spillovers = results['total_spillovers']
        from_spillovers = results['from_spillovers']
        to_spillovers = results['to_spillovers']
        net_spillovers = results['net_spillovers']
        
        # 创建图表
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # 绘制总溢出指数
        axes[0].plot(dates, total_spillovers, 'b-', linewidth=2, label='总溢出指数')
        axes[0].set_title('总溢出指数 (Total Spillover Index)')
        axes[0].set_ylabel('溢出比例')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 绘制各变量的方向性溢出
        for i in range(self.n_vars):
            axes[1].plot(dates, to_spillovers[:, i], linestyle='-', 
                        label=f'{variable_names[i]} - 流入')
            axes[1].plot(dates, from_spillovers[:, i], linestyle='--', 
                        label=f'{variable_names[i]} - 流出')
            axes[1].plot(dates, net_spillovers[:, i], linestyle=':', 
                        label=f'{variable_names[i]} - 净溢出')
        
        axes[1].set_title('方向性溢出效应')
        axes[1].set_ylabel('溢出比例')
        axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1].grid(True, alpha=0.3)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        plt.savefig('spillover_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig, axes
    
    def run_complete_analysis(self, data_path, variable_names=None):
        """运行完整分析流程"""
        # 1. 加载和预处理数据
        dates, returns = self.load_and_preprocess_data(data_path)
        
        # 2. ADF检验
        adf_results = self.adf_test(returns)
        print(f"ADF检验结果: {adf_results}")
        
        # 3. 选择最优滞后阶数
        optimal_lag = self.select_var_lag(returns)
        
        # 4. 全样本VAR估计
        print("\n=== 全样本VAR分析 ===")
        var_results, ar_coeffs, covariance, is_stable = self.estimate_var_model(returns, optimal_lag)
        
        # 5. 全样本FEVD计算
        gfevd_full = self.compute_gfevd(ar_coeffs, covariance, horizon=5)
        gfevd_5_full = gfevd_full[5]
        
        # 6. 全样本溢出指标
        total_spillover, from_spillover, to_spillover, net_spillover, normalized_gfevd = \
            self.compute_spillover_indicators(gfevd_5_full)
        
        print(f"\n全样本溢出指标:")
        print(f"总溢出指数: {total_spillover:.4f}")
        for i in range(self.n_vars):
            var_name = variable_names[i] if variable_names else f'变量{i+1}'
            print(f"{var_name}: 流入={to_spillover[i]:.4f}, 流出={from_spillover[i]:.4f}, 净溢出={net_spillover[i]:.4f}")
        
        # 7. 滚动窗口分析
        print("\n=== 滚动窗口分析 ===")
        rolling_results = self.rolling_window_analysis(returns, dates)
        
        # 8. 绘制结果
        if variable_names is None:
            variable_names = [f'变量{i+1}' for i in range(self.n_vars)]
        
        self.plot_results(rolling_results, variable_names)
        
        # 9. 保存结果
        output = {
            'full_sample': {
                'total_spillover': total_spillover,
                'from_spillover': from_spillover,
                'to_spillover': to_spillover,
                'net_spillover': net_spillover,
                'gfevd_matrix': normalized_gfevd
            },
            'rolling_window': rolling_results,
            'var_model': {
                'ar_coeffs': ar_coeffs,
                'covariance': covariance,
                'is_stable': is_stable
            }
        }
        
        return output

# 使用示例
if __name__ == "__main__":
    # 创建分析器实例
    analyzer = VARSpilloverAnalysis(window_size=200, max_lag=5)
    
    # 运行完整分析
    try:
        # 请替换为您的实际数据路径和变量名称
        data_path = 'C:/Users/86158/Desktop/数据.xlsx'
        variable_names = ['股票', '债券', '外汇']  # 根据实际数据修改
        
        results = analyzer.run_complete_analysis(data_path, variable_names)
        
        # 打印摘要统计
        print("\n=== 分析完成 ===")
        print(f"滚动窗口数量: {len(results['rolling_window']['total_spillovers'])}")
        print(f"平均总溢出指数: {np.mean(results['rolling_window']['total_spillovers']):.4f}")
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()