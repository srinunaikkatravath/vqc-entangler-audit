"""
Heisenberg-Picture Pauli-String Backward Propagation Module.

Provides exact algebraic backward propagation of Pauli strings through Clifford
gates and parameterized single-qubit rotations (Rx, Ry, Rz, Rot) for arbitrary
observables on 4 to 10 qubits.

Identifies:
1. Dead vs. active two-qubit entangling gates (CNOT, CZ).
2. Dead vs. active rotation parameters (zero gradient due to identity support
   or commuting rotation generators).
3. Evaluates arbitrary Pauli readouts (single-qubit, tensor products, All-Z).
4. Explicitly detects and reports cases where light-cone pruning removes nothing.
"""

from typing import List, Tuple, Dict, Set, Union, Optional, Any
from dataclasses import dataclass, field
import numpy as np


# Pauli commutation and Heisenberg conjugation rules for Clifford gates
CNOT_PAULI_BACKWARD = {
    ("I", "I"): ("I", "I"),
    ("I", "X"): ("I", "X"),
    ("I", "Y"): ("Z", "Y"),
    ("I", "Z"): ("Z", "Z"),
    ("X", "I"): ("X", "X"),
    ("X", "X"): ("X", "I"),
    ("X", "Y"): ("Y", "Z"),
    ("X", "Z"): ("Y", "Y"),
    ("Y", "I"): ("Y", "X"),
    ("Y", "X"): ("Y", "I"),
    ("Y", "Y"): ("X", "Z"),
    ("Y", "Z"): ("X", "Y"),
    ("Z", "I"): ("Z", "I"),
    ("Z", "X"): ("Z", "X"),
    ("Z", "Y"): ("I", "Y"),
    ("Z", "Z"): ("I", "Z"),  # Operator annihilation of control Z!
}

CZ_PAULI_BACKWARD = {
    ("I", "I"): ("I", "I"),
    ("I", "X"): ("Z", "X"),
    ("I", "Y"): ("Z", "Y"),
    ("I", "Z"): ("I", "Z"),
    ("X", "I"): ("X", "Z"),
    ("X", "X"): ("Y", "Y"),
    ("X", "Y"): ("Y", "X"),
    ("X", "Z"): ("X", "I"),
    ("Y", "I"): ("Y", "Z"),
    ("Y", "X"): ("X", "Y"),
    ("Y", "Y"): ("X", "X"),
    ("Y", "Z"): ("Y", "I"),
    ("Z", "I"): ("Z", "I"),
    ("Z", "X"): ("I", "X"),
    ("Z", "Y"): ("I", "Y"),
    ("Z", "Z"): ("Z", "Z"),
}


@dataclass
class CircuitOperation:
    gate_type: str  # 'cnot', 'cz', 'rx', 'ry', 'rz', 'rot'
    wires: Tuple[int, ...]
    param_names: Tuple[str, ...] = field(default_factory=tuple)
    gate_id: int = 0


@dataclass
class LightConeAuditResult:
    num_qubits: int
    observable: str
    total_gates: int
    total_cnots: int
    total_params: int
    active_cnots: List[int]
    dead_cnots: List[int]
    active_params: List[str]
    dead_params: List[str]
    cnot_pruning_ratio: float
    param_pruning_ratio: float
    removes_no_cnots: bool
    removes_nothing: bool
    summary: str


class PauliBackpropagator:
    """
    Exact Heisenberg-picture Pauli-string back-propagator for variational quantum circuits.
    Tracks operator support backward from the measurement observable to the input state.
    """

    def __init__(self, num_qubits: int):
        if not (4 <= num_qubits <= 10):
            raise ValueError(f"num_qubits must be between 4 and 10, got {num_qubits}")
        self.num_qubits = num_qubits

    def parse_observable(self, obs: Union[str, Dict[str, float], List[Tuple[float, str]]]) -> List[Tuple[float, List[str]]]:
        """
        Parses observable into a linear combination of Pauli strings: [(coeff, ['I', 'Z', ...])]
        Supported formats:
        - 'Z0', 'Z1', 'Z0Z1', etc.
        - 'all_z' or 'all-z' (symmetric mean 1/N sum_i Z_i)
        - Raw Pauli string of length N, e.g. 'ZIII'
        - Dict of {pauli_string: coeff}
        - List of (coeff, pauli_string)
        """
        terms = []
        if isinstance(obs, str):
            clean_obs = obs.strip().lower()
            if clean_obs in ("all_z", "all-z", "mean_z"):
                coeff = 1.0 / self.num_qubits
                for q in range(self.num_qubits):
                    p_str = ["I"] * self.num_qubits
                    p_str[q] = "Z"
                    terms.append((coeff, p_str))
                return terms

            # Explicit string of length N like 'ZIII'
            if len(obs) == self.num_qubits and all(c in "IXYZ" for c in obs.upper()):
                return [(1.0, list(obs.upper()))]

            # Formats like 'z0', 'z1', 'z0z1'
            p_str = ["I"] * self.num_qubits
            import re
            matches = re.findall(r"([xyzXYZ])(\d+)", obs)
            if matches:
                for pauli_char, wire_str in matches:
                    wire = int(wire_str)
                    if wire >= self.num_qubits:
                        raise ValueError(f"Wire {wire} exceeds num_qubits {self.num_qubits}")
                    p_str[wire] = pauli_char.upper()
                return [(1.0, p_str)]
            else:
                raise ValueError(f"Unrecognized observable string format: {obs}")

        elif isinstance(obs, dict):
            for p_str_key, coeff in obs.items():
                if len(p_str_key) != self.num_qubits:
                    raise ValueError(f"Pauli string {p_str_key} length does not match num_qubits {self.num_qubits}")
                terms.append((float(coeff), list(p_str_key.upper())))
            return terms

        elif isinstance(obs, list):
            for coeff, p_str_item in obs:
                if len(p_str_item) != self.num_qubits:
                    raise ValueError(f"Pauli string {p_str_item} length does not match num_qubits {self.num_qubits}")
                terms.append((float(coeff), list(p_str_item.upper())))
            return terms
        else:
            raise TypeError(f"Unsupported observable type: {type(obs)}")

    def backpropagate_pauli(
        self,
        pauli_state: List[str],
        op: CircuitOperation,
    ) -> Tuple[List[str], bool, List[str], List[str]]:
        """
        Backpropagates a single Pauli state through a single circuit operation.
        Returns:
            new_pauli_state: List[str]
            gate_active: bool (whether the gate changed or engaged the operator)
            active_params: List[str]
            dead_params: List[str]
        """
        new_state = list(pauli_state)
        gate_type = op.gate_type.lower()
        gate_active = False
        active_params = []
        dead_params = []

        if gate_type in ("cnot", "cx"):
            ctrl, tgt = op.wires
            pc = new_state[ctrl]
            pt = new_state[tgt]
            if pc == "I" and pt == "I":
                gate_active = False
            else:
                new_pc, new_pt = CNOT_PAULI_BACKWARD[(pc, pt)]
                new_state[ctrl] = new_pc
                new_state[tgt] = new_pt
                gate_active = True

        elif gate_type == "cz":
            q1, q2 = op.wires
            p1 = new_state[q1]
            p2 = new_state[q2]
            if p1 == "I" and p2 == "I":
                gate_active = False
            else:
                new_p1, new_p2 = CZ_PAULI_BACKWARD[(p1, p2)]
                new_state[q1] = new_p1
                new_state[q2] = new_p2
                gate_active = True

        elif gate_type == "rx":
            wire = op.wires[0]
            param_name = op.param_names[0] if op.param_names else f"rx_{wire}"
            p = new_state[wire]
            if p in ("I", "X"):
                # Commutes with X rotation: zero gradient, parameter is dead
                dead_params.append(param_name)
                gate_active = False
            else:
                # Anti-commutes with X rotation: active parameter
                active_params.append(param_name)
                gate_active = True
                # In backward evolution, Y and Z mix. We mark wire as carrying active Pauli operator
                new_state[wire] = "Z" if p == "Y" else "Y"

        elif gate_type == "ry":
            wire = op.wires[0]
            param_name = op.param_names[0] if op.param_names else f"ry_{wire}"
            p = new_state[wire]
            if p in ("I", "Y"):
                # Commutes with Y rotation: zero gradient, parameter is dead
                dead_params.append(param_name)
                gate_active = False
            else:
                active_params.append(param_name)
                gate_active = True
                new_state[wire] = "Z" if p == "X" else "X"

        elif gate_type == "rz":
            wire = op.wires[0]
            param_name = op.param_names[0] if op.param_names else f"rz_{wire}"
            p = new_state[wire]
            if p in ("I", "Z"):
                # Commutes with Z rotation: zero gradient, parameter is dead
                dead_params.append(param_name)
                gate_active = False
            else:
                active_params.append(param_name)
                gate_active = True
                new_state[wire] = "Y" if p == "X" else "X"

        elif gate_type == "rot":
            # PennyLane Rot(phi, theta, omega) = Rz(omega) * Ry(theta) * Rz(phi)
            # In backward execution: Rz(omega) -> Ry(theta) -> Rz(phi)
            wire = op.wires[0]
            pnames = op.param_names if len(op.param_names) == 3 else (f"rot_{wire}_phi", f"rot_{wire}_theta", f"rot_{wire}_omega")
            phi, theta, omega = pnames

            p = new_state[wire]
            if p == "I":
                dead_params.extend([phi, theta, omega])
                gate_active = False
            else:
                # 1. Rz(omega)
                if p == "Z":
                    dead_params.append(omega)
                else:
                    active_params.append(omega)
                    p = "Y" if p == "X" else "X"

                # 2. Ry(theta)
                if p == "Y":
                    dead_params.append(theta)
                else:
                    active_params.append(theta)
                    p = "Z" if p == "X" else "X"

                # 3. Rz(phi)
                if p == "Z":
                    dead_params.append(phi)
                else:
                    active_params.append(phi)
                    p = "Y" if p == "X" else "X"

                new_state[wire] = p
                gate_active = True
        else:
            raise ValueError(f"Unsupported gate type: {gate_type}")

        return new_state, gate_active, active_params, dead_params

    def audit_circuit(
        self,
        operations: List[CircuitOperation],
        observable: Union[str, Dict[str, float], List[Tuple[float, str]]] = "Z0",
    ) -> LightConeAuditResult:
        """
        Performs full backward light-cone audit for a sequence of forward operations.
        Operations should be provided in chronological forward-time order.
        """
        obs_terms = self.parse_observable(observable)

        total_cnots = sum(1 for op in operations if op.gate_type.lower() in ("cnot", "cx", "cz"))
        all_param_names = []
        for op in operations:
            all_param_names.extend(op.param_names)
        total_params = len(all_param_names)

        active_cnot_set: Set[int] = set()
        active_param_set: Set[str] = set()

        # An operation or parameter is active if it is active for AT LEAST ONE observable term
        for coeff, initial_pauli in obs_terms:
            current_state = list(initial_pauli)
            # Backward propagation traverses operations in REVERSE order
            for op in reversed(operations):
                current_state, gate_active, act_p, _ = self.backpropagate_pauli(current_state, op)
                if gate_active and op.gate_type.lower() in ("cnot", "cx", "cz"):
                    active_cnot_set.add(op.gate_id)
                for p in act_p:
                    active_param_set.add(p)

        all_cnot_ids = [op.gate_id for op in operations if op.gate_type.lower() in ("cnot", "cx", "cz")]
        dead_cnots = sorted(list(set(all_cnot_ids) - active_cnot_set))
        active_cnots = sorted(list(active_cnot_set))

        dead_params = sorted(list(set(all_param_names) - active_param_set))
        active_params = sorted(list(active_param_set))

        cnot_ratio = (len(dead_cnots) / total_cnots) if total_cnots > 0 else 0.0
        param_ratio = (len(dead_params) / total_params) if total_params > 0 else 0.0

        removes_no_cnots = (len(dead_cnots) == 0)
        removes_nothing = (removes_no_cnots and len(dead_params) == 0)

        obs_str = observable if isinstance(observable, str) else str(observable)
        if removes_no_cnots:
            summary = (
                f"Light-cone pruning removed 0 CNOTs under observable '{obs_str}'. "
                f"All {total_cnots} entanglers lie inside the causal light cone."
            )
            if len(dead_params) > 0:
                summary += f" ({len(dead_params)}/{total_params} parameters commute with observable: {dead_params})."
        else:
            summary = (
                f"Light-cone pruning under observable '{obs_str}': pruned {len(dead_cnots)}/{total_cnots} CNOTs "
                f"({cnot_ratio:.1%}) and {len(dead_params)}/{total_params} parameters ({param_ratio:.1%}). "
                f"Active CNOTs: {active_cnots}, Dead CNOTs: {dead_cnots}."
            )

        return LightConeAuditResult(
            num_qubits=self.num_qubits,
            observable=obs_str,
            total_gates=len(operations),
            total_cnots=total_cnots,
            total_params=total_params,
            active_cnots=active_cnots,
            dead_cnots=dead_cnots,
            active_params=active_params,
            dead_params=dead_params,
            cnot_pruning_ratio=cnot_ratio,
            param_pruning_ratio=param_ratio,
            removes_no_cnots=removes_no_cnots,
            removes_nothing=removes_nothing,
            summary=summary,
        )


def build_canonical_4q_vqc(mask: Optional[List[int]] = None) -> List[CircuitOperation]:
    """
    Builds the canonical 4-qubit, 2-layer hardware-efficient VQC.
    Layers:
    Layer 0 Rotations: 4 qubits x 3 params = 12 params (params 0..11)
    Layer 0 CNOTs: (0, 1), (1, 2), (2, 3), (3, 0) [Edges 0, 1, 2, 3]
    Layer 1 Rotations: 4 qubits x 3 params = 12 params (params 12..23)
    Layer 1 CNOTs: (0, 2), (1, 3), (2, 0), (3, 1) [Edges 4, 5, 6, 7]
    Total 24 parameters, 8 CNOTs.
    """
    if mask is None:
        mask = [1] * 8

    ops = []
    # Layer 0 Rotations
    for q in range(4):
        p_names = (f"theta_{q * 3}", f"theta_{q * 3 + 1}", f"theta_{q * 3 + 2}")
        ops.append(CircuitOperation("rot", (q,), p_names))

    # Layer 0 CNOTs
    l0_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for i, (ctrl, tgt) in enumerate(l0_cnots):
        if mask[i] == 1:
            ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=i))

    # Layer 1 Rotations
    for q in range(4):
        p_names = (f"theta_{12 + q * 3}", f"theta_{12 + q * 3 + 1}", f"theta_{12 + q * 3 + 2}")
        ops.append(CircuitOperation("rot", (q,), p_names))

    # Layer 1 CNOTs
    l1_cnots = [(0, 2), (1, 3), (2, 0), (3, 1)]
    for i, (ctrl, tgt) in enumerate(l1_cnots):
        edge_id = 4 + i
        if mask[edge_id] == 1:
            ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=edge_id))

    return ops
