"""
Functional Equivalence Class Detection for Variational Quantum Circuits.

Groups circuit masks that compute the exact same mathematical function by
comparing output predictions over random feature inputs and parameter vectors.
Computes:
1. Number of distinct equivalence classes.
2. Canonical representative for each class (minimal CNOT count).
3. Effective causal CNOT count per class.
"""

from typing import List, Dict, Tuple, Optional, Callable, Any
import numpy as np
import pennylane as qml


class FunctionalEquivalenceDetector:
    """
    Detects functional equivalence classes among circuit architectures or CNOT masks
    by evaluating output signatures on randomized inputs and parameters.
    """

    def __init__(
        self,
        num_qubits: int = 4,
        n_layers: int = 2,
        tol: float = 1e-6,
        n_samples: int = 8,
        n_param_sets: int = 4,
        seed: int = 42,
    ):
        self.num_qubits = num_qubits
        self.n_layers = n_layers
        self.tol = tol
        self.n_samples = n_samples
        self.n_param_sets = n_param_sets
        self.seed = seed

        # Generate fixed test data
        rng = np.random.RandomState(seed)
        self.test_inputs = rng.uniform(0.0, np.pi, size=(n_samples, num_qubits))
        self.test_params = rng.uniform(0.0, 2.0 * np.pi, size=(n_param_sets, n_layers, num_qubits, 3))

        # PennyLane device
        self.dev = qml.device("default.qubit", wires=num_qubits)

    def _create_qnode(self, mask: List[int]):
        """Creates PennyLane QNode for a given 8-CNOT mask under canonical topology."""
        dev = self.dev
        n_qubits = self.num_qubits

        l0_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]
        l1_cnots = [(0, 2), (1, 3), (2, 0), (3, 1)]

        @qml.qnode(dev)
        def circuit(inputs, params):
            # Encoding
            for q in range(n_qubits):
                qml.RY(inputs[q], wires=q)

            # Layer 0 Rotations
            for q in range(n_qubits):
                qml.Rot(params[0, q, 0], params[0, q, 1], params[0, q, 2], wires=q)

            # Layer 0 CNOTs
            for i, (ctrl, tgt) in enumerate(l0_cnots):
                if mask[i] == 1:
                    qml.CNOT(wires=[ctrl, tgt])

            # Layer 1 Rotations
            for q in range(n_qubits):
                qml.Rot(params[1, q, 0], params[1, q, 1], params[1, q, 2], wires=q)

            # Layer 1 CNOTs
            for i, (ctrl, tgt) in enumerate(l1_cnots):
                edge_id = 4 + i
                if mask[edge_id] == 1:
                    qml.CNOT(wires=[ctrl, tgt])

            return qml.expval(qml.PauliZ(0))

        return circuit

    def compute_signature(self, mask: List[int]) -> np.ndarray:
        """Computes evaluation signature vector for a mask across test grid."""
        circuit = self._create_qnode(mask)
        sig = []
        for x in self.test_inputs:
            for p in self.test_params:
                val = float(circuit(x, p))
                sig.append(val)
        return np.asarray(sig, dtype=np.float64)

    def detect_classes(
        self,
        masks: Optional[List[List[int]]] = None,
    ) -> Dict[str, Any]:
        """
        Classifies all given masks into functional equivalence classes.
        If masks is None, evaluates all 256 binary masks for the 8-CNOT architecture.
        """
        if masks is None:
            # Generate all 256 masks
            masks = []
            for b in range(256):
                m = [(b >> (7 - i)) & 1 for i in range(8)]
                masks.append(m)

        # Compute signatures
        signatures = []
        for m in masks:
            sig = self.compute_signature(m)
            signatures.append(sig)

        signatures = np.asarray(signatures)
        n_masks = len(masks)

        classes: List[List[int]] = []  # list of mask index lists
        class_representatives: List[np.ndarray] = []

        for idx in range(n_masks):
            sig = signatures[idx]
            matched = False
            for c_id, rep_sig in enumerate(class_representatives):
                max_diff = np.max(np.abs(sig - rep_sig))
                if max_diff < self.tol:
                    classes[c_id].append(idx)
                    matched = True
                    break
            if not matched:
                class_representatives.append(sig)
                classes.append([idx])

        # Post-process into structured summary
        class_details = []
        for c_id, member_indices in enumerate(classes):
            member_masks = [masks[i] for i in member_indices]
            # Canonical mask is the one with minimum active CNOTs (sparsest)
            cnot_counts = [sum(m) for m in member_masks]
            min_cnot_idx = int(np.argmin(cnot_counts))
            canonical_mask = member_masks[min_cnot_idx]
            min_cnots = cnot_counts[min_cnot_idx]

            class_details.append({
                "class_id": c_id,
                "size": len(member_masks),
                "effective_cnot_count": min_cnots,
                "canonical_mask": canonical_mask,
                "member_masks": member_masks,
            })

        # Sort classes by effective CNOT count then size
        class_details.sort(key=lambda x: (x["effective_cnot_count"], -x["size"]))

        return {
            "num_masks_evaluated": n_masks,
            "num_distinct_classes": len(classes),
            "classes": class_details,
        }


def detect_functional_equivalence_classes(
    masks: Optional[List[List[int]]] = None,
    num_qubits: int = 4,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Convenience functional wrapper for equivalence class detection."""
    detector = FunctionalEquivalenceDetector(num_qubits=num_qubits, tol=tol)
    return detector.detect_classes(masks=masks)
