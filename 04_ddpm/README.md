# Denosiing Diffusion Probabilistic Models

![DDPM](/assets/DDPM.png)

## Forward Diffusion Process

### 单步前向扩散

概率分布

$$
    q(\mathbf{x}_t|\mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t;\sqrt{1-\beta_t}\mathbf{x}_{t-1}, \beta_t\mathbf{I}) \quad q(\mathbf{x_{1:T}}|\mathbf{x}_0) = \prod^T_{t=1}q(\mathbf{x}_t|\mathbf{x}_{t-1})
$$

重参数化

$$
    \mathbf{x}_t = \sqrt{1 - \beta_t}\mathbf{x}_{t-1} + \sqrt{\beta_t} \boldsymbol{\epsilon}_t
$$

其中

$$
    \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \\
    \alpha_t = 1 - \beta_t
$$

则：

```math
\boxed{
    \mathbf{x}_t = \sqrt{\alpha_t}\mathbf{x}_{t-1} + \sqrt{1-\alpha_t} \boldsymbol{\epsilon}_t
}
```

### 多步前向扩散

如果按照马尔可夫链逐步计算，需要经过：

$$
\mathbf{x}_0\rightarrow \mathbf{x}_1\rightarrow \mathbf{x}_2\rightarrow\cdots\rightarrow \mathbf{x}_t
$$

由于高斯随机变量的线性组合仍然服从高斯分布

```math
\begin{aligned}
    \mathbf{x}_1 &= \sqrt{\alpha_1}\mathbf{x}_0 + \sqrt{1 - \alpha_1}\epsilon_1 \\
    \mathbf{x}_2 &= \sqrt{\alpha_2}\mathbf{x}_1 + \sqrt{1 - \alpha_2}\epsilon_2 \\
    &=\sqrt{\alpha_2}(\sqrt{\alpha_1}\mathbf{x}_0 + \sqrt{1 - \alpha_1}\epsilon_1) + \sqrt{1 - \alpha_2}\epsilon_2\\
    &= \sqrt{\alpha_2\alpha_1}\mathbf{x}_0 + \sqrt{\alpha_2(1-\alpha_1)}\epsilon_1 + \sqrt{1 - \alpha_2}\epsilon_2
\end{aligned}
```

由于两个独立标准高斯噪声的加权和仍然是高斯噪声，合并后的噪声方差为：

$$
    \sigma^2 = \alpha_2(1-\alpha_1) + \sqrt{1-\alpha_2} = 1 - \alpha_1\alpha_2
$$

因此

$$
    \mathbf{x}_2 = \sqrt{\alpha_1\alpha_2}\mathbf{x}_0 + \sqrt{1 - \alpha_1\alpha_2}\epsilon
$$

推广到任意时间步$t$，定义

$$
    \bar\alpha_t = \prod^t_{i=1}\alpha_i
$$

可得

$$
\boxed{
    \mathbf{x}_t = \sqrt{\bar{\alpha_t}}\mathbf{x}_0 + \sqrt{1-\bar{\alpha_t}} \boldsymbol{\epsilon}
}\\
    \epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

对应的条件概率分布为：

$$
    q(\mathbf{x}_t|\mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar\alpha_t}\mathbf{x}_0, 1 - \bar\alpha_t\mathbf{I})
$$

当$T$足够大且噪声适当时：

$$
    \bar\alpha_T \approx 0
$$

因此

$$
    \mathbf{x}_T \approx \epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

至此，成功将复杂的真实数据分布转换成容易采样的标准高斯分布。

## Reverse Diffusion Process

因为真实数据的概率密度未知，因此真实反向状态转移分布 $`q(\mathbf{x}_{t-1}|\mathbf{x}_t)`$ 无法计算，因此需要 $`p_\theta`$ 模型来近似这些条件概率。

反向扩散希望学习以下状态转移：

$$
\mathbf{x}_T\rightarrow\mathbf{x}_{T-1}\rightarrow\cdots\rightarrow\mathbf{x}_1\rightarrow\mathbf{x}_0
$$

$$
    p_\theta(\mathbf{x}_{0:T}) = p(\mathbf{x}_T)\prod^T_{t=1}p_\theta(x_{t-1}|x_t)
$$

其中，初始分布为

$$
    p(\mathbf{x}_T) = \mathcal{N}(\mathbf{x}_T; \mathbf{0}, \mathbf{I})
$$

单步反向状态转移分布为

$$
p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_{t}) = \mathcal{N}(\mathbf{x}_{t-1};\boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t))
$$

根据重参数化，对于各向同性协方差 $\boldsymbol{\Sigma}_\theta=\sigma_t^2\mathbf I$，反向采样可以写为：

$$
    \mathbf{x}_{t-1} = \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) + \sigma_t\mathbf{z} \quad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

$q(\mathbf{x}_{t-1}|\mathbf{x}_t)$无法计算，it is noteworthy that the reverse conditional probability is tractable when conditioned on $\mathbf{x}_0$:

$$
    q(\mathbf{x}_{t-1} \vert \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_{t-1}; \color{blue}{\tilde{\boldsymbol{\mu}}}(\mathbf{x}_t, \mathbf{x}_0), \color{red}{\tilde{\beta}_t} \mathbf{I})
$$

利用贝叶斯公式

$$
q(\mathbf{x}_{t-1}|\mathbf{x}_t,\mathbf{x}_0)=\frac{q(\mathbf{x}_t|\mathbf{x}_{t-1},\mathbf{x}_0)q(\mathbf{x}_{t-1}|\mathbf{x}_0)}{q(\mathbf{x}_t|\mathbf{x}_0)}
$$

根据马尔可夫性质，给定 $\mathbf{x}_{t-1}$ 后，$\mathbf{x}_t$ 的条件分布不再依赖于 $\mathbf{x}_0$：

$$
q(\mathbf{x}_t|\mathbf{x}_{t-1},\mathbf{x}_0)=q(\mathbf{x}_t|\mathbf{x}_{t-1})
$$

因此：

$$
q(\mathbf{x}_{t-1}|\mathbf{x}_t,\mathbf{x}_0)=\frac{q(\mathbf{x}_t|\mathbf{x}_{t-1})q(\mathbf{x}_{t-1}|\mathbf{x}_0)}{q(\mathbf{x}_t|\mathbf{x}_0)}
$$

其中，右侧三项均可计算

$$
\begin{aligned}
    q(\mathbf{x}_t|\mathbf{x}_{t-1}) &= \mathcal{N}(\mathbf{x}_t;\sqrt{\alpha_t}\mathbf{x}_{t-1}, \beta_t\mathbf{I})\\
    q(\mathbf{x}_{t-1}|\mathbf{x}_0) &= \mathcal{N}(\mathbf{x}_{t-1}; \sqrt{\bar\alpha_{t-1}}\mathbf{x}_0, 1 - \bar\alpha_{t-1}\mathbf{I}) \\
    q(\mathbf{x}_t|\mathbf{x}_0) &= \mathcal{N}(\mathbf{x}_t; \sqrt{\bar\alpha_t}\mathbf{x}_0, 1 - \bar\alpha_t\mathbf{I})
\end{aligned}
$$

由于高斯密度关于待求变量的乘积经归一化后仍为高斯密度，因此可以推导出：

```math
\boxed{
    q(\mathbf{x}_{t-1} \vert \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_{t-1}; \color{blue}{\tilde{\boldsymbol{\mu}}}(\mathbf{x}_t, \mathbf{x}_0), \color{red}{\tilde{\beta}_t} \mathbf{I})
}
```

where

$$
\tilde{\boldsymbol\mu}_t(\mathbf{x}_t,\mathbf{x}_0)
=\frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1-\bar{\alpha}_t}\mathbf{x}_0
+
\frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\mathbf{x}_t
\quad
\tilde{\beta}_t=\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t
$$

### Noise Prediction

对于 $\tilde{\boldsymbol\mu}_t$ ，训练时 $\mathbf{x}_0$ 已知，推理时未知，DDPM 利用前向扩散的闭式表达式解决这个问题。

对于

$$
\mathbf{x}_t=\sqrt{\bar{\alpha}_t}\mathbf{x}_0+\sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}
$$

移项可得

$$
\mathbf{x}_0=\frac{\mathbf{x}_t-\sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}}{\sqrt{\bar{\alpha}_t}}
$$

可以发现，如果已知当前带噪数据 $\mathbf{x}_t$ 和累计噪声 $\boldsymbol{\epsilon}$ ，就能计算出原始数据 $\mathbf{x}_0$。

带入后验均值公式：

$$
\tilde{\boldsymbol\mu}_t=\frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1-\bar{\alpha}_t}\frac{\mathbf{x}_t-\sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}}{\sqrt{\bar{\alpha}_t}}+\frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\mathbf{x}_t
$$

利用 $`\sqrt{\bar{\alpha}_t}=\sqrt{\alpha_t}\sqrt{\bar{\alpha}_{t-1}}`$ ，可得

$$
\tilde{\boldsymbol\mu}_t=\frac1{\sqrt{\alpha_t}}\left(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}\right)
$$

该公式消除了对真实数据 $\mathbf{x}_0$ 的显式依赖，转而依赖于噪声 $\boldsymbol{\epsilon}$。

推理时不知道真实噪音，但可以训练一个神经网络来预测，使用预测噪音  $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\approx\boldsymbol{\epsilon}$ 替换真实噪音

```math
\boxed{
\boldsymbol{\mu}_\theta(\mathbf{x}_t,t)
=
\frac1{\sqrt{\alpha_t}}
\left(
\mathbf{x}_t-
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}
\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)
\right)
}
```

### 完整的 Reverse Diffusion 采样公式

将预测均值代入高斯重参数化：

```math
\mathbf{x}_{t-1}
=
\boldsymbol{\mu}_\theta(\mathbf{x}_t,t)
+\sigma_t\mathbf z
```

得到 DDPM 最重要的反向采样公式：

```math
\boxed{
\mathbf{x}_{t-1}
=
\frac1{\sqrt{\alpha_t}}
\left(
\mathbf{x}_t-
\frac{\beta_t}
{\sqrt{1-\bar{\alpha}_t}}
\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)
\right)
+\sigma_t\mathbf z
}
```

其中：

```math
\mathbf z\sim\mathcal N(\mathbf0,\mathbf I)
```

可以将公式分解为四部分。
| 数学表达式                                                                          | 作用                     |
| ----------------------------------------------------------------------------------- | ------------------------ |
| $\mathbf{x}_t$                                                                      | 当前带噪数据             |
| $`\displaystyle-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta`$ | 根据预测噪声进行去噪修正 |
| $\displaystyle\frac1{\sqrt{\alpha_t}}$                                              | 补偿前向过程的信号衰减   |
| $\sigma_t\mathbf z$                                                                 | 注入反向采样所需的随机性 |

为什么反向去噪还要添加噪声？ 因为反向过程的目标不是简单地寻找一个最可能的结果，而是从条件概率分布中采样。

### Simplified Training Objective

DDPM论文发现，去除不同时间步的显式损失权重，直接使用噪声预测 MSE，可以获得更好的样本生成质量。

最终训练目标为:

```math
\boxed{
\mathcal L_{\text{simple}}
=
\mathbb E_{\mathbf{x}_0,t,\boldsymbol{\epsilon}}
\left[
\left\|
\boldsymbol{\epsilon}
-
\boldsymbol{\epsilon}_\theta
\left(
\sqrt{\bar{\alpha}_t}\mathbf{x}_0+
\sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon},
t
\right)
\right\|^2
\right]
}
```

## Appendix

### Reparameterization

重参数化（Reparameterization） 是深度生成模型中的一种重要数学技巧，其核心思想是：将随机变量的采样过程转换为确定性函数与独立随机噪声的组合，从而使随机采样过程能够参与梯度反向传播。

#### 为什么需要重参数化？

假设神经网络输出高斯分布的两个参数：均值 $\mu_\theta$ 和标准差 $\sigma_\theta$。

我们希望从该高斯分布中采样(该高斯采样作为神经网络的一个节点时，梯度无法反向传播)：

$$
    z\sim\mathcal{N}(\mu_\theta,\sigma_\theta^2)
$$

然后根据采样结果计算损失：

$$
    \mathcal{L} = f(z)
$$

最终通过梯度下降更新网络参数 $\theta$，但直接将**采样操作**视为一个随机节点时，普通的反向传播无法直接通过该节点计算路径梯。

#### 重参数化的数学原理

假设：

$$
    z\sim\mathcal{N}(\mu,\sigma^2)
$$

可以将其等价地表示为：

$$
    \epsilon\sim\mathcal{N}(0,1)
$$

$$
    z=\mu+\sigma\epsilon
$$

也就是说，原本从任意高斯分布中采样的问题，被转换为三个操作：

- 从标准正态分布中采样 $\epsilon$。
- 通过乘以 $\sigma$ 缩放分布。
- 通过加上 $\mu$ 平移分布。
  
#### 为什么两种表达是等价的？

根据数学期望：

$$
\begin{aligned}
\mathbb{E}[z]
&=\mathbb{E}[\mu+\sigma\epsilon]\\
&=\mu+\sigma\mathbb{E}[\epsilon]\\
&=\mu
\end{aligned}
$$

根据方差计算公式：

$$
\begin{aligned}
Var(z)
&=Var(\mu+\sigma\epsilon)\\
&=\sigma^2Var(\epsilon)\\
&=\sigma^2
\end{aligned}
$$

由于高斯随机变量经过仿射变换后仍然服从高斯分布，因此：

$$
z\sim\mathcal{N}(\mu,\sigma^2)
$$

## References

- [Lil'Log - What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/), 2021
- [Hugging Face - The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion)，2022
- [MIT - Introduction to Flow Matching and Diffusion Models](https://diffusion.csail.mit.edu/2026/index.html), 2026
