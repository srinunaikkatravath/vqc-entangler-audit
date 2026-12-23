import os
os.environ["MPLCONFIGDIR"] = ".mplcache"
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

dev = qml.device("default.qubit", wires=4)

@qml.qnode(dev, interface="autograd")
def circuit(weights, x):
    qml.AngleEmbedding(x, wires=range(4), rotation="Y")
    # Layer 0
    for q in range(4):
        qml.Rot(weights[0, q, 0], weights[0, q, 1], weights[0, q, 2], wires=q)
    for c, t in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        qml.CNOT(wires=[c, t])
    # Layer 1
    for q in range(4):
        qml.Rot(weights[1, q, 0], weights[1, q, 1], weights[1, q, 2], wires=q)
    for c, t in [(0, 2), (1, 3), (2, 0), (3, 1)]:
        qml.CNOT(wires=[c, t])
    return qml.expval(qml.PauliZ(0))

x = pnp.array([0.5, 1.2, 2.1, 0.8], requires_grad=False)
rng = np.random.RandomState(42)

# Test over 10 random weight sets to ensure not an accidental zero
max_abs_grads = np.zeros((2, 4, 3))
grad_fn = qml.grad(circuit)

for s in range(10):
    w_raw = rng.uniform(0.1, 2 * np.pi - 0.1, size=(2, 4, 3))
    w = pnp.array(w_raw, requires_grad=True)
    g = grad_fn(w, x)
    max_abs_grads = np.maximum(max_abs_grads, np.abs(np.array(g)))

print("=== MAX ABSOLUTE PARAMETER GRADIENTS OVER 10 RANDOM INITIALIZATIONS ===")
print("Layer 0 (Rot = [phi, theta, omega]):")
for q in range(4):
    print(f"  Qubit {q}: phi={max_abs_grads[0, q, 0]:.4e}, theta={max_abs_grads[0, q, 1]:.4e}, omega={max_abs_grads[0, q, 2]:.4e}")

print("\nLayer 1 (Rot = [phi, theta, omega]):")
for q in range(4):
    print(f"  Qubit {q}: phi={max_abs_grads[1, q, 0]:.4e}, theta={max_abs_grads[1, q, 1]:.4e}, omega={max_abs_grads[1, q, 2]:.4e}")
