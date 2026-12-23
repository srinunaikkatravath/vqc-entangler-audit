import numpy as np
import pennylane as qml

dev = qml.device("default.qubit", wires=4)

def check_step_by_step():
    rng = np.random.RandomState(42)
    x = rng.uniform(0, np.pi, size=(1, 4))
    params = rng.uniform(0, 2*np.pi, size=(2, 4, 3))
    
    # Check 1: RY encoding
    @qml.qnode(dev)
    def q_ry(x):
        for q in range(4):
            qml.RY(x[0, q], wires=q)
        return qml.state()
    
    st_qml = q_ry(x)
    c = np.cos(x / 2.0)
    s = np.sin(x / 2.0)
    q0 = np.array([c[0, 0], s[0, 0]])
    q1 = np.array([c[0, 1], s[0, 1]])
    q2 = np.array([c[0, 2], s[0, 2]])
    q3 = np.array([c[0, 3], s[0, 3]])
    st_np = np.einsum('a,b,c,d->abcd', q0, q1, q2, q3).flatten()
    print("RY state diff:", np.max(np.abs(st_qml - st_np)))
    
    # Check 2: Rot gate matrix
    for q in range(4):
        p, t, w = params[0, q]
        m_qml = qml.Rot.compute_matrix(p, t, w)
        # PennyLane Rot matrix definition:
        # [[cos(t/2)*exp(-i(p+w)/2), -sin(t/2)*exp(-i(w-p)/2)],
        #  [sin(t/2)*exp(i(w-p)/2),   cos(t/2)*exp(i(p+w)/2)]]
        c_t = np.cos(t / 2.0)
        s_t = np.sin(t / 2.0)
        m_calc = np.array([
            [c_t * np.exp(-0.5j * (p + w)), -s_t * np.exp(-0.5j * (w - p))],
            [s_t * np.exp(0.5j * (w - p)),   c_t * np.exp(0.5j * (p + w))]
        ])
        print(f"Rot q{q} diff:", np.max(np.abs(m_qml - m_calc)))

if __name__ == "__main__":
    check_step_by_step()
