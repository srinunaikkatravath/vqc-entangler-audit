"""
Phase 2e Item 4(a): Convergence Curve Tracking and Visualization.
Records optimization loss trajectories for 0-CNOT, Ring-CNOT, Linear-CNOT, and Re-uploading
to demonstrate convergence properties under Adam and COBYLA.
Saves figure to figures/phase2e_convergence_curves.png.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import pennylane as qml

from src.data_preprocessing import prepare_dataset

FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def run_convergence_curves():
    print("=" * 80)
    print("PHASE 2e - ITEM 4(a): GENERATING CONVERGENCE CURVES")
    print("=" * 80)

    prep = prepare_dataset("pima", random_state=42)
    X = prep.X_train_4q[:250]
    y = prep.y_train[:250]

    dev = qml.device("default.qubit", wires=4)

    def make_qnode(topo, reup=False):
        @qml.qnode(dev, interface="autograd")
        def circ(feat, w):
            qml.AngleEmbedding(feat, wires=range(4), rotation="Y")
            for l in range(2):
                if l > 0 and reup:
                    qml.AngleEmbedding(feat, wires=range(4), rotation="Y")
                for i in range(4):
                    qml.Rot(*w[l, i], wires=i)
                if topo == "ring":
                    stride = (l % 3) + 1
                    for i in range(4):
                        qml.CNOT(wires=[i, (i + stride) % 4])
                elif topo == "linear":
                    for i in range(3):
                        qml.CNOT(wires=[i, i + 1])
                elif topo == "0-cnot":
                    pass
            return qml.expval(qml.PauliZ(0))
        return circ

    architectures = {
        "0-CNOT": (make_qnode("0-cnot"), False, "#1f77b4"),
        "Ring-CNOT (8 CNOTs)": (make_qnode("ring"), False, "#ff7f0e"),
        "Linear-CNOT (6 CNOTs)": (make_qnode("linear"), False, "#2ca02c"),
        "Ring-CNOT (Re-uploading)": (make_qnode("ring", reup=True), True, "#d62728"),
    }

    plt.figure(figsize=(9, 5.5), dpi=300)

    for name, (qn, reup, color) in architectures.items():
        rng = np.random.RandomState(42)
        w0 = rng.uniform(0, 2 * np.pi, size=24)
        bias0 = 0.0
        init_p = np.append(w0, bias0)

        history = []

        def loss_fn(p):
            w = p[:24].reshape((2, 4, 3))
            b = p[24]
            preds = np.asarray(qn(X, w), dtype=float)
            z = np.clip(preds + b, -30, 30)
            probs = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-7
            loss = -np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))
            history.append(float(loss))
            return loss

        minimize(loss_fn, init_p, method="COBYLA", options={"maxiter": 250, "rhobeg": 0.2})
        plt.plot(history, label=f"{name} (Final Loss: {history[-1]:.4f})", color=color, linewidth=2.0)
        print(f"  {name:25s} | Initial Loss: {history[0]:.4f} -> Final Loss: {history[-1]:.4f} ({len(history)} evals)")

    plt.xlabel("Function Evaluation Step", fontsize=12, fontweight="bold")
    plt.ylabel("Binary Cross-Entropy Loss", fontsize=12, fontweight="bold")
    plt.title("Optimization Convergence Trajectories (COBYLA, 250 Budget)", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, fontsize=10, loc="upper right")
    plt.tight_layout()

    out_fig = os.path.join(FIGURES_DIR, "phase2e_convergence_curves.png")
    plt.savefig(out_fig)
    plt.close()
    print(f"\nSaved convergence plot to {out_fig}")


if __name__ == "__main__":
    run_convergence_curves()
