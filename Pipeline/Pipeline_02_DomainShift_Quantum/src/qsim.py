"""Exact batched state-vector simulator in torch (checked against PennyLane in tests.py).

State: (B, 2**n) complex; qubit 0 is the most significant bit (PennyLane convention). Angles are
scalars or (B,). Works under torch.func.vmap, so hundreds of circuits train in one GPU call.
"""
import torch


def zero_state(B, n, device):
    s = torch.zeros(B, 2 ** n, dtype=torch.complex64, device=device)
    s[:, 0] = 1
    return s


def _split(s, q, n):
    v = s.reshape(s.shape[0], 2 ** q, 2, 2 ** (n - q - 1))
    return v[:, :, 0], v[:, :, 1]


def _join(a, b, s):
    return torch.stack([a, b], 2).reshape(s.shape)


def _ang(t):
    return t[:, None, None] if t.dim() == 1 else t


def ry(s, t, q, n):
    a, b = _split(s, q, n)
    c, d = torch.cos(_ang(t) / 2), torch.sin(_ang(t) / 2)
    return _join(c * a - d * b, d * a + c * b, s)


def rx(s, t, q, n):
    a, b = _split(s, q, n)
    c, d = torch.cos(_ang(t) / 2), -1j * torch.sin(_ang(t) / 2)
    return _join(c * a + d * b, d * a + c * b, s)


def rz(s, t, q, n):
    a, b = _split(s, q, n)
    e = torch.exp(-0.5j * _ang(t))
    return _join(e * a, e.conj() * b, s)


def _bit(q, n, device):
    return (torch.arange(2 ** n, device=device) >> (n - 1 - q)) & 1


def cnot(s, c, t, n):
    i = torch.arange(2 ** n, device=s.device)
    return s[:, i ^ (_bit(c, n, s.device) << (n - 1 - t))]


def rzz(s, t, a, b, n):
    z = (1 - 2 * _bit(a, n, s.device)) * (1 - 2 * _bit(b, n, s.device))
    t = t[:, None] if t.dim() == 1 else t
    return s * torch.exp(-0.5j * t * z)


def controlled(gate, s, t, c, q, n):
    m = _bit(c, n, s.device).bool()
    return torch.where(m, gate(s, t, q, n), s)


def expval(s, n, paulis="XYZ", qubits=None):
    """(B, len(qubits) * len(paulis)); order: all qubits for the first Pauli, then the next."""
    qs = range(n) if qubits is None else qubits
    out = []
    ab = [_split(s, q, n) for q in qs]
    for p in paulis:
        for a, b in ab:
            if p == "Z":
                e = (a.abs() ** 2 - b.abs() ** 2).sum((1, 2))
            else:
                r = (a.conj() * b).sum((1, 2))
                e = 2 * (r.real if p == "X" else r.imag)
            out.append(e)
    return torch.stack(out, 1)


def apply_2q(s, U, a, b, n):
    """Apply a 4x4 unitary to qubits a < b."""
    v = s.reshape(len(s), 2 ** a, 2, 2 ** (b - a - 1), 2, 2 ** (n - b - 1))
    return torch.einsum("pqrs,birjsk->bipjqk", U.reshape(2, 2, 2, 2), v).reshape(s.shape)
