import numpy as np

W, H = 1280, 720
CX, CY = W / 2.0, H / 2.0
SRC_W = 2560
U0 = SRC_W / 2.0
BUTTONS = {
    "left": (560, 320, 640, 400),
    "right": (1920, 320, 2000, 400),
}
Y_AXIS = (0.0, 1.0, 0.0)


def make_office(seed=7):
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (SRC_W, H), (28, 46, 52))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, SRC_W, 90], fill=(20, 28, 32))
    d.rectangle([0, 520, SRC_W, H], fill=(40, 36, 34))
    for u in range(0, SRC_W, 80):
        d.line([u, 90, u, 520], fill=(60, 86, 94), width=1)
    for v in range(90, 520, 80):
        d.line([0, v, SRC_W, v], fill=(60, 86, 94), width=1)
    for (a, b) in [(180, 420), (2140, 2380)]:
        d.rectangle([a, 150, b, 520], fill=(14, 16, 20), outline=(120, 120, 128), width=6)
    d.rectangle([760, 180, 920, 330], fill=(150, 90, 40), outline=(220, 200, 160), width=4)
    d.ellipse([805, 215, 875, 285], fill=(230, 210, 120))
    d.rectangle([1640, 180, 1800, 330], fill=(60, 90, 150), outline=(220, 200, 160), width=4)
    d.polygon([(1720, 205), (1760, 300), (1680, 300)], fill=(230, 230, 240))
    d.rectangle([1180, 90, 1380, 112], fill=(235, 235, 200))
    d.rectangle([980, 470, 1580, 560], fill=(86, 62, 44), outline=(40, 28, 20), width=4)
    d.rectangle([1160, 340, 1400, 470], fill=(10, 12, 14), outline=(150, 150, 150), width=6)
    d.rectangle([1176, 356, 1384, 454], fill=(30, 110, 90))
    d.rectangle([1260, 470, 1300, 486], fill=(150, 150, 150))
    colours = {"left": (40, 190, 80), "right": (210, 50, 50)}
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 44)
        small = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 18)
    except OSError:
        font = small = ImageFont.load_default()
    for name, (u0, v0, u1, v1) in BUTTONS.items():
        d.rectangle([u0 - 8, v0 - 8, u1 + 8, v1 + 8], fill=(200, 200, 205))
        d.rectangle([u0, v0, u1, v1], fill=colours[name])
        d.text(((u0 + u1) / 2, (v0 + v1) / 2), name[0].upper(), fill="white", font=font, anchor="mm")
    for u in range(0, SRC_W, 160):
        d.text((u + 4, 4), str(u), fill=(200, 200, 200), font=small)
    arr = np.asarray(img).astype(np.int16)
    arr += rng.integers(-3, 4, size=arr.shape, dtype=np.int16)
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_rays(f, dtype=np.float64, stride=1):
    x = np.arange(0, W, stride, dtype=dtype)
    y = np.arange(0, H, stride, dtype=dtype)
    X, Y = np.meshgrid(x, y)
    return np.stack([(X - CX).ravel(), (Y - CY).ravel(), np.full(X.size, f, dtype=dtype)])


def matrix_from_axis_angle(axis, angle, dtype=np.float64):
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = np.cos(angle) * np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.outer(u, u)
    return R.astype(dtype)


def rotate_matrix(r, R):
    x, y, z = r
    out = np.empty_like(r)
    out[0] = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z
    out[1] = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z
    out[2] = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
    return out


def quat_from_axis_angle(axis, angle, dtype=np.float64):
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    s = np.sin(angle / 2)
    return tuple(np.asarray([np.cos(angle / 2), u[0] * s, u[1] * s, u[2] * s], dtype=dtype))


def hamilton(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def rotate_quat(r, q):
    p = (np.zeros_like(r[0]), r[0], r[1], r[2])
    q_inv = (q[0], -q[1], -q[2], -q[3])
    res = hamilton(hamilton(q, p), q_inv)
    return np.stack(res[1:])


def _blade_sign(a, b):
    a >>= 1
    s = 0
    while a:
        s += bin(a & b).count("1")
        a >>= 1
    return -1 if s & 1 else 1


ROTOR_BLADES = [0, 3, 6, 5]
VEC_BLADES = [1, 2, 4]


def _terms(blades_a, blades_b, keep=None):
    out = []
    for ia, ba in enumerate(blades_a):
        for ib, bb in enumerate(blades_b):
            o = ba ^ bb
            if keep is None or o in keep:
                out.append((ia, ib, _blade_sign(ba, bb), o))
    return out


_RV = _terms(ROTOR_BLADES, VEC_BLADES)
_ODD = [1, 2, 4, 7]
_PR = _terms(_ODD, ROTOR_BLADES, keep=VEC_BLADES)


def rotor_from_axis_angle(axis, angle, dtype=np.float64):
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    s = np.sin(angle / 2)
    return np.asarray([np.cos(angle / 2), -u[2] * s, -u[0] * s, u[1] * s], dtype=dtype)


def rotate_rotor(r, R):
    Rrev = (R[0], -R[1], -R[2], -R[3])
    vec = {1: r[0], 2: r[1], 4: r[2]}
    P = {}
    for ia, ib, sg, o in _RV:
        t = (sg * R[ia]) * vec[VEC_BLADES[ib]]
        P[o] = t if o not in P else P[o] + t
    res = {}
    for ia, ib, sg, o in _PR:
        t = (sg * Rrev[ib]) * P[_ODD[ia]]
        res[o] = t if o not in res else res[o] + t
    return np.stack([res[1], res[2], res[4]])


def cylinder_uv(rr, f):
    x, y, z = rr
    theta = np.arctan2(x, z)
    rho = np.hypot(x, z)
    return U0 + f * theta, CY + f * y / rho


def forward_closed(x, y, psi, f):
    X = x - CX
    theta = np.arctan(X / f)
    return U0 + f * (theta + psi), CY + f * (y - CY) / np.hypot(X, f)


def inverse_closed(u, v, psi, f):
    theta = (u - U0) / f - psi
    return CX + f * np.tan(theta), CY + (v - CY) / np.cos(theta)


def sample(src, u, v, shape=None):
    ui = np.clip(np.rint(u).astype(np.intp), 0, SRC_W - 1)
    vi = np.clip(np.rint(v).astype(np.intp), 0, H - 1)
    return src[vi, ui].reshape((H, W, 3) if shape is None else (*shape, 3))


def render(src, rays, f, psi, method="rotor", axis=Y_AXIS, shape=None):
    if method == "matrix":
        rr = rotate_matrix(rays, matrix_from_axis_angle(axis, psi, rays.dtype))
    elif method == "quaternion":
        rr = rotate_quat(rays, quat_from_axis_angle(axis, psi, rays.dtype))
    elif method == "rotor":
        rr = rotate_rotor(rays, rotor_from_axis_angle(axis, psi, rays.dtype))
    else:
        raise ValueError(method)
    u, v = cylinder_uv(rr, f)
    return sample(src, u, v, shape)


def pan_limit(f):
    return (U0 - f * np.arctan(CX / f)) / f
