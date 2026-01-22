import torch
import torch.nn as nn
import torchquantum as tq
import torchquantum.functional as tqf
from math import pi
import numpy as np

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)


class FixedTQLayer(tq.QuantumModule):
    def __init__(self, n_qubits=2):
        super().__init__()
        self.n_wires = n_qubits
        self.u3_params = nn.Parameter(pi * torch.rand(3))
        self.cu3_params = nn.Parameter(pi * torch.rand(3))
        self.measure = tq.MeasureAll(tq.PauliZ)

    def forward(self, x):
        bsz = x.shape[0]
        qdev = tq.QuantumDevice(n_wires=self.n_wires, bsz=bsz, device=x.device)

        # 统一的数据编码方式：ry → rz → rx → ry
        for q in range(self.n_wires):
            tqf.ry(qdev, wires=q, params=x[:, q, 0].unsqueeze(-1))
            tqf.rz(qdev, wires=q, params=x[:, q, 1].unsqueeze(-1))
            tqf.rx(qdev, wires=q, params=x[:, q, 2].unsqueeze(-1))
            tqf.ry(qdev, wires=q, params=x[:, q, 3].unsqueeze(-1))

        # 应用参数化U3门（所有量子比特相同参数）
        for q in range(self.n_wires):
            tqf.u3(qdev, wires=q, params=self.u3_params.unsqueeze(0))

        # 应用CU3门（TQ的CU3: theta, phi, lam，gamma=0）
        if self.n_wires > 1:
            tqf.cu3(qdev, wires=[0, 1], params=self.cu3_params.unsqueeze(0))

        return self.measure(qdev)


class FixedQiskitLayer(nn.Module):
    def __init__(self, n_qubits=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.u3_params = nn.Parameter(pi * torch.rand(3))
        self.cu3_params = nn.Parameter(pi * torch.rand(3))  # 仅存3个核心参数，gamma固定为0

    def forward(self, x):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
        from qiskit.quantum_info import SparsePauliOp

        bsz = x.shape[0]
        results = []

        for batch in range(bsz):
            qc = QuantumCircuit(self.n_qubits)

            # 与TQ完全一致的数据编码顺序（剥离梯度避免警告）
            for q in range(self.n_qubits):
                qc.ry(float(x[batch, q, 0].detach()), q)
                qc.rz(float(x[batch, q, 1].detach()), q)
                qc.rx(float(x[batch, q, 2].detach()), q)
                qc.ry(float(x[batch, q, 3].detach()), q)

            # 应用U3门（Qiskit u: theta, phi, lam → 与TQ一致）
            u3_vals = [float(p.detach()) for p in self.u3_params]
            for q in range(self.n_qubits):
                qc.u(*u3_vals, q)

            if self.n_qubits > 1:
                # cu(theta, phi, lam, gamma, control_qubit, target_qubit)
                cu3_vals = [float(p.detach()) for p in self.cu3_params]  # theta, phi, lam
                gamma = 0.0  # 与TQ的CU3保持一致（无额外相位）
                control_qubit = 0
                target_qubit = 1
                qc.cu(*cu3_vals, gamma, control_qubit, target_qubit)  # 正确的6参数传参

            # 计算Pauli-Z期望值（与TQ MeasureAll完全等价）
            statevector = Statevector(qc)
            exp_vals = []
            for q in range(self.n_qubits):
                pauli_str = 'I' * q + 'Z' + 'I' * (self.n_qubits - q - 1)
                observable = SparsePauliOp.from_list([(pauli_str, 1.0)])
                exp_vals.append(statevector.expectation_value(observable).real)

            results.append(torch.tensor(exp_vals, dtype=torch.float32))

        return torch.stack(results)


def compare_fixed_implementations():
    # 创建测试数据
    x = pi * torch.rand(2, 2, 4)  # [batch, qubit, features]

    # 同步TQ和Qiskit的参数（确保完全一致）
    tq_layer = FixedTQLayer()
    qi_layer = FixedQiskitLayer()

    with torch.no_grad():
        qi_layer.u3_params.data.copy_(tq_layer.u3_params.data)
        qi_layer.cu3_params.data.copy_(tq_layer.cu3_params.data)

    # 运行对比
    tq_out = tq_layer(x)
    qi_out = qi_layer(x)

    # 输出结果
    import qiskit
    print(f"Qiskit 版本: {qiskit.__version__}")
    print("=== 输出对比（保留6位小数）===")
    print("TorchQuantum 输出:\n", np.round(tq_out.detach().numpy(), 6))
    print("Qiskit 输出:\n", np.round(qi_out.detach().numpy(), 6))
    print("最大差异（保留8位小数）:", np.round(torch.max(torch.abs(tq_out - qi_out)).item(), 8))


if __name__ == "__main__":
    compare_fixed_implementations()
