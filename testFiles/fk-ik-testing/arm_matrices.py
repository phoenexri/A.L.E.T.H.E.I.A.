import numpy as np

# ---- Arm dimensions (meters) -- change to match your MuJoCo PARAMS ----
H   = 0.10   # shoulder height above the base
L1  = 0.15   # upper arm length with telescope fully retracted
L2  = 0.15   # forearm length (elbow to tip)
TEL_MAX = 0.15  # telescope travel

# ---- Building blocks: 4x4 homogeneous transforms ----
def rot_z(a):
    """Rotate about z (base yaw). Positive = counter-clockwise seen from above."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0],
                     [s,  c, 0, 0],
                     [0,  0, 1, 0],
                     [0,  0, 0, 1]])

def rot_pitch(a):
    """Rotate about the -y axis (your shoulder/elbow axis "0 -1 0"). Positive = tip goes up."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, -s, 0],
                     [0, 1,  0, 0],
                     [s, 0,  c, 0],
                     [0, 0,  0, 1]])

def trans(x, y, z):
    """Move without rotating."""
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T

# ---- Forward kinematics as a chain of matrices ----
def fk_matrix(q):
    yaw, sh, tel, el = q
    T = (rot_z(yaw)               # base turns
         @ trans(0, 0, H)         # up to the shoulder
         @ rot_pitch(sh)          # shoulder tilts
         @ trans(L1 + tel, 0, 0)  # along the upper arm (incl. telescope) to the elbow
         @ rot_pitch(el)          # elbow bends
         @ trans(L2, 0, 0))       # along the forearm to the tip
    return T                      # T[:3,3] = tip position, T[:3,:3] = tip orientation

def fk_trig(q):
    """Your original trig version, to check the matrix one against."""
    yaw, sh, tel, el = q
    r = (L1 + tel) * np.cos(sh) + L2 * np.cos(sh + el)
    z = H + (L1 + tel) * np.sin(sh) + L2 * np.sin(sh + el)
    return np.array([r * np.cos(yaw), r * np.sin(yaw), z])

# ---- IK option 1: closed form (geometry), telescope held fixed ----
def ik_closed(p, tel=0.0, elbow=-1):
    x, y, z = p
    yaw = np.arctan2(y, x)
    r, h = np.hypot(x, y), z - H
    a = L1 + tel
    c = (r*r + h*h - a*a - L2*L2) / (2 * a * L2)
    if abs(c) > 1 + 1e-9:
        raise ValueError("out of reach with this telescope length")
    el = elbow * np.arccos(np.clip(c, -1, 1))
    sh = np.arctan2(h, r) - np.arctan2(L2 * np.sin(el), a + L2 * np.cos(el))
    return np.array([yaw, sh, tel, el])

# ---- IK option 2: numerical, using the Jacobian matrix ----
def jacobian(q, eps=1e-6):
    """3x4 matrix: column i = how the tip moves when joint i moves a tiny bit."""
    J = np.zeros((3, 4))
    p0 = fk_matrix(q)[:3, 3]
    for i in range(4):
        dq = np.zeros(4); dq[i] = eps
        J[:, i] = (fk_matrix(q + dq)[:3, 3] - p0) / eps
    return J

def ik_numeric(target, q0=None, iters=200, damping=0.01, tol=1e-6):
    q = np.array([0.0, 0.3, 0.0, -0.6]) if q0 is None else np.array(q0, float)
    for _ in range(iters):
        err = target - fk_matrix(q)[:3, 3]           # how far off the tip is
        if np.linalg.norm(err) < tol:
            break
        J = jacobian(q)
        # damped least squares: dq = J^T (J J^T + λ² I)^-1 err
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), err)
        q = q + dq
        q[2] = np.clip(q[2], 0.0, TEL_MAX)           # telescope can't go past its limits
    return q, np.linalg.norm(err)

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    rng = np.random.default_rng(0)
    worst = 0
    for _ in range(1000):
        q = np.array([rng.uniform(-3, 3), rng.uniform(-1, 1.5), rng.uniform(0, TEL_MAX), rng.uniform(-2.5, 0)])
        worst = max(worst, np.abs(fk_matrix(q)[:3, 3] - fk_trig(q)).max())
    print("matrix FK vs trig FK, worst difference:", worst)

    q = np.array([np.radians(30), np.radians(20), 0.05, np.radians(-40)])
    T = fk_matrix(q)
    print("tip pose T =\n", T)

    target = T[:3, 3]
    qc = ik_closed(target, tel=0.05)
    print("closed-form IK:", qc, " tip error:", np.linalg.norm(fk_matrix(qc)[:3, 3] - target))
    qn, e = ik_numeric(target)
    print("numeric IK:    ", qn, " tip error:", e)
