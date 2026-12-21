# math-kit

一个**零第三方依赖**的 Python 数学工具箱：只用标准库，把「数值稳定」当成第一目标，而不是把函数堆在一起。

写它的原因很实际：很多看似简单的公式（方差、softmax、求和）在数据量一大或量级一悬殊时就会悄悄失真，而这类错误不会报错，只会给出一个错的数。这个包里每个函数都配了对照测试，证明「换一种写法就会错，而这版不会」。

## 安装

```bash
python -m pip install -e ".[test]"
```

发布后也可 `pip install mathkit-yz`（导入名仍是 `mathkit`）。

要求 Python ≥ 3.11，无运行时依赖。

## 覆盖内容

| 模块 | 内容 | 稳定性要点 |
| --- | --- | --- |
| `stability` | `kahan_sum`、`pairwise_sum`、`log_sum_exp`、`softmax`、`sigmoid` | 大数不溢出、小数不丢失 |
| `stats` | `mean`、`variance`（Welford）、`covariance`、`quantile`、`median`、`zscore` | 均值很大时方差不抵消 |
| `linalg` | `dot`、`matmul`、`transpose`、`solve`（部分主元高斯消元）、`det` | 主元选取、奇异矩阵显式报错 |
| `roots` | `bisection`、`newton`、`trapezoid`、`simpson` | 括号法保证收敛、牛顿不收敛时报错 |
| `distributions` | `normal_pdf/cdf/ppf` | `ppf` 用二分求逆，避免近似表 |

## 快速示例

```python
import mathkit as mk

# 大偏移下的方差：朴素公式会算错，这里不会
values = [1e9 + 1, 1e9 + 2, 1e9 + 3]
print(mk.variance(values, ddof=1))   # 1.0

# 1000 分的 logits 也能安全归一化
print(mk.softmax([1000.0, 1001.0, 999.0]))

# 解线性方程组
print(mk.solve([[3, 2], [1, 4]], [7, 9]))   # [1.0, 2.0]
```

## 测试

```bash
python -m pytest
```

测试分两类：

1. **正确性**：与已知解析值对照（如 Simpson 对三次多项式精确、`normal_ppf(0.975) ≈ 1.95996`）；
2. **稳定性**：同一组数据用朴素写法和本包写法对比，断言朴素写法确实失真，本包不失真。

CI 在 Python 3.11 / 3.12 / 3.13 上每次推送都跑一遍。

## 设计原则

- **零依赖**：只用标准库，方便审计与嵌入；
- **错误要显式**：奇异矩阵、无括号区间、零方差，一律抛错而不是返回一个看似合理的数；
- **每个函数都有对照测试**：不靠「看起来对」。

## 许可

许可证见 [LICENSE](LICENSE)。