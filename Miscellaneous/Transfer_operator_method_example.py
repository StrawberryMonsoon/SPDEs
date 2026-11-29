import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh


def solve_transfer_operator(beta, phi_max, dphi, k=4):
    # Field-space grid
    phi = np.arange(-phi_max, phi_max + dphi, dphi)

    # Bettencourt phi^4 potential
    V = -0.5 * phi ** 2 + 0.25 * phi ** 4

    # Matrix coefficients
    kinetic_diag = 1.0 / (beta ** 2 * dphi ** 2)
    kinetic_offdiag = -1.0 / (2.0 * beta ** 2 * dphi ** 2)

    main = kinetic_diag + V
    off = kinetic_offdiag * np.ones(len(phi) - 1)

    # Sparse Hamiltonian
    H = diags(
        [off, main, off],
        offsets=[-1, 0, 1],
        format="csr"
    )

    # Lowest k eigenpairs
    evals, evecs = eigsh(H, k=k, which="SA")

    # Sort them
    idx = np.argsort(evals)
    evals = evals[idx]
    evecs = evecs[:, idx]

    # Continuum normalization
    for n in range(k):
        norm = np.sqrt(
            np.sum(np.abs(evecs[:, n]) ** 2) * dphi
        )
        evecs[:, n] /= norm

    return phi, evals, evecs


import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh


def solve_transfer_operator(beta, phi_max, dphi, k=4):
    # Field-space grid
    phi = np.arange(-phi_max, phi_max + dphi, dphi)

    # Bettencourt phi^4 potential
    V = -0.5 * phi ** 2 + 0.25 * phi ** 4

    # Matrix coefficients
    kinetic_diag = 1.0 / (beta ** 2 * dphi ** 2)
    kinetic_offdiag = -1.0 / (2.0 * beta ** 2 * dphi ** 2)

    main = kinetic_diag + V
    off = kinetic_offdiag * np.ones(len(phi) - 1)

    # Sparse Hamiltonian
    H = diags(
        [off, main, off],
        offsets=[-1, 0, 1],
        format="csr"
    )

    # Lowest k eigenpairs
    evals, evecs = eigsh(H, k=k, which="SA")

    # Sort them
    idx = np.argsort(evals)
    evals = evals[idx]
    evecs = evecs[:, idx]

    # Continuum normalization
    for n in range(k):
        norm = np.sqrt(
            np.sum(np.abs(evecs[:, n]) ** 2) * dphi
        )
        evecs[:, n] /= norm

    return phi, evals, evecs