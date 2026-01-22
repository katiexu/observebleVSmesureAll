运算结果： 

    网络完全一致.py
    Qiskit 版本: 1.4.3
    === 输出对比（保留6位小数）===
    TorchQuantum 输出:
     [[-0.10787  -0.130992]
     [ 0.240748 -0.247669]]
    Qiskit 输出:
     [[-0.130992 -0.10787 ]
     [-0.247669  0.240748]]
    最大差异（保留8位小数）: 0.48841703
---
    修复后.py
    Qiskit 版本: 1.4.3
    === 输出对比（保留6位小数）===
    TorchQuantum 输出:
     [[-0.10787  -0.130992]
     [ 0.240748 -0.247669]]
    Qiskit 输出:
     [[-0.10787  -0.130992]
     [ 0.240748 -0.247669]]
    最大差异（保留8位小数）: 1.5e-07

结论： 量子网络的门操作 / 参数 / 输入是一致的，但量子比特的测量顺序发生了颠倒，导致输出数值完全错位，并非 MeasureAll 和 Qiskit 期望值计算的逻辑不等价，而是代码中测量结果的索引顺序不匹配。

一、结果异常的根源分析
1. 数值特征先定位问题
你看到的输出特征：


    TorchQuantum 输出：[[a, b], [c, d]]
    Qiskit 输出：[[b, a], [d, c]]
    最大差异大（0.488）：是因为数值错位（比如 a 和 b 互换），而非数值本身计算错误。


2. 根本原因：Qiskit 侧的量子比特测量顺序颠倒

在 Qiskit 代码中，你构造 Pauli 算符的逻辑是：

TorchQuantum 的 MeasureAll(tq.PauliZ) 输出顺序是按量子比特编号从 0 到 n-1，而 Qiskit 的 Statevector 在部分版本中，量子比特的位序是反向的（Qiskit 默认是 little-endian，TQ 是 big-endian）。


举个例子：

    TQ 中，2 比特系统的状态是 |q0 q1⟩（q0 是第 0 位，q1 是第 1 位）；
    Qiskit 中，2 比特系统的状态是 |q1 q0⟩（q1 是第 0 位，q0 是第 1 位）；
    导致你计算的 ⟨Z⟩ 结果，q0 和 q1 顺序完全颠倒。

二、修正方案（保证测量顺序一致）
只需在 Qiskit 侧收集结果后反转列表，即可让输出顺序与 TQ 完全对齐

增加代码

    exp_vals = []
    for q in range(self.n_qubits):
        pauli_str = 'I' * q + 'Z' + 'I' * (self.n_qubits - q - 1)
        observable = SparsePauliOp.from_list([(pauli_str, 1.0)])
        exp_vals.append(statevector.expectation_value(observable).real)
    exp_vals = exp_vals[::-1]  # 关键：反转列表，匹配TQ的比特顺序

    results.append(torch.tensor(exp_vals, dtype=torch.float32))