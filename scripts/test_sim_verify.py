import numpy as np
import pennylane as qml

dev = qml.device("default.qubit", wires=4)

l0_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]
l1_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]

@qml.qnode(dev)
def qml_circuit(x_batch, params, mask):
    for q in range(4):
        qml.RY(x_batch[:, q], wires=q)
    # Layer 0
    for q in range(4):
        qml.Rot(params[0, q, 0], params[0, q, 1], params[0, q, 2], wires=q)
    for i, (ctrl, tgt) in enumerate(l0_cnots):
        if mask[i] == 1:
            qml.CNOT(wires=[ctrl, tgt])
    # Layer 1
    for q in range(4):
        qml.Rot(params[1, q, 0], params[1, q, 1], params[1, q, 2], wires=q)
    for i, (ctrl, tgt) in enumerate(l1_cnots):
        if mask[4 + i] == 1:
            qml.CNOT(wires=[ctrl, tgt])
    return [qml.expval(qml.PauliZ(i)) for i in range(4)]

def rot_matrix(p, t, w):
    c_t = np.cos(t / 2.0)
    s_t = np.sin(t / 2.0)
    return np.array([
        [c_t * np.exp(-0.5j * (p + w)), -s_t * np.exp(-0.5j * (w - p))],
        [s_t * np.exp(0.5j * (w - p)),   c_t * np.exp(0.5j * (p + w))]
    ], dtype=np.complex128)

def np_circuit(X, params, mask):
    # X: (N, 4)
    # params: (2, 4, 3)
    # mask: (8,)
    N = X.shape[0]
    c = np.cos(X / 2.0)
    s = np.sin(X / 2.0)
    q0 = np.stack([c[:, 0], s[:, 0]], axis=1) # (N, 2)
    q1 = np.stack([c[:, 1], s[:, 1]], axis=1)
    q2 = np.stack([c[:, 2], s[:, 2]], axis=1)
    q3 = np.stack([c[:, 3], s[:, 3]], axis=1)
    
    psi = np.einsum('na,nb,nc,nd->nabcd', q0, q1, q2, q3) # (N, 2, 2, 2, 2)
    
    # Layer 0 Rotations
    U0 = [rot_matrix(*params[0, q]) for q in range(4)]
    psi = np.einsum('ia,nabcd->nibcd', U0[0], psi)
    psi = np.einsum('jb,nibcd->nijcd', U0[1], psi)
    psi = np.einsum('kc,nijcd->nijkd', U0[2], psi)
    psi = np.einsum('ld,nijkd->nijkl', U0[3], psi)
    
    # Layer 0 CNOTs: (0,1), (1,2), (2,3), (3,0)
    if mask[0]:
        tmp = psi[:, 1, 0, :, :].copy()
        psi[:, 1, 0, :, :] = psi[:, 1, 1, :, :]
        psi[:, 1, 1, :, :] = tmp
    if mask[1]:
        tmp = psi[:, :, 1, 0, :].copy()
        psi[:, :, 1, 0, :] = psi[:, :, 1, 1, :]
        psi[:, :, 1, 1, :] = tmp
    if mask[2]:
        tmp = psi[:, :, :, 1, 0].copy()
        psi[:, :, :, 1, 0] = psi[:, :, :, 1, 1]
        psi[:, :, :, 1, 1] = tmp
    if mask[3]:
        tmp = psi[:, 0, :, :, 1].copy()
        psi[:, 0, :, :, 1] = psi[:, 1, :, :, 1]
        psi[:, 1, :, :, 1] = tmp
        
    # Layer 1 Rotations
    U1 = [rot_matrix(*params[1, q]) for q in range(4)]
    psi = np.einsum('ia,nabcd->nibcd', U1[0], psi)
    psi = np.einsum('jb,nibcd->nijcd', U1[1], psi)
    psi = np.einsum('kc,nijcd->nijkd', U1[2], psi)
    psi = np.einsum('ld,nijkd->nijkl', U1[3], psi)
    
    # Layer 1 CNOTs: (0,1), (1,2), (2,3), (3,0)
    if mask[4]:
        tmp = psi[:, 1, 0, :, :].copy()
        psi[:, 1, 0, :, :] = psi[:, 1, 1, :, :]
        psi[:, 1, 1, :, :] = tmp
    if mask[5]:
        tmp = psi[:, :, 1, 0, :].copy()
        psi[:, :, 1, 0, :] = psi[:, :, 1, 1, :]
        psi[:, :, 1, 1, :] = tmp
    if mask[6]:
        tmp = psi[:, :, :, 1, 0].copy()
        psi[:, :, :, 1, 0] = psi[:, :, :, 1, 1]
        psi[:, :, :, 1, 1] = tmp
    if mask[7]:
        tmp = psi[:, 0, :, :, 1].copy()
        psi[:, 0, :, :, 1] = psi[:, 1, :, :, 1]
        psi[:, 1, :, :, 1] = tmp
        
    probs = np.real(psi * np.conj(psi)) # (N, 2, 2, 2, 2)
    
    z0 = np.sum(probs[:, 0, :, :, :], axis=(1, 2, 3)) - np.sum(probs[:, 1, :, :, :], axis=(1, 2, 3))
    z1 = np.sum(probs[:, :, 0, :, :], axis=(1, 2, 3)) - np.sum(probs[:, :, 1, :, :], axis=(1, 2, 3))
    z2 = np.sum(probs[:, :, :, 0, :], axis=(1, 2, 3)) - np.sum(probs[:, :, :, 1, :], axis=(1, 2, 3))
    z3 = np.sum(probs[:, :, :, :, 0], axis=(1, 2, 3)) - np.sum(probs[:, :, :, :, 1], axis=(1, 2, 3))
    
    return [z0, z1, z2, z3]

if __name__ == "__main__":
    rng = np.random.RandomState(42)
    X = rng.uniform(0, np.pi, size=(10, 4))
    params = rng.uniform(0, 2*np.pi, size=(2, 4, 3))
    mask = [1, 0, 1, 1, 0, 1, 1, 0]
    
    qml_res = qml_circuit(X, params, mask)
    np_res = np_circuit(X, params, mask)
    
    max_err = max(np.max(np.abs(qml_res[i] - np_res[i])) for i in range(4))
    print(f"Verification against PennyLane max_err: {max_err:.2e}")
