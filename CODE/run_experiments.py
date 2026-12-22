import gc, json, platform, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
import panorama_core as pc

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"],
                     "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
RES = {}
METHODS = ["matrix", "quaternion", "rotor"]


def operator(method, psi, dtype):
    if method == "matrix":
        return pc.matrix_from_axis_angle(pc.Y_AXIS, psi, dtype), pc.rotate_matrix
    if method == "quaternion":
        return pc.quat_from_axis_angle(pc.Y_AXIS, psi, dtype), pc.rotate_quat
    return pc.rotor_from_axis_angle(pc.Y_AXIS, psi, dtype), pc.rotate_rotor


def hardware():
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    return {"cpu": cpu, "python": platform.python_version(), "numpy": np.__version__,
            "os": platform.platform()}


def e1_agreement(f=800.0):
    psis = np.deg2rad(np.linspace(-50, 50, 41))
    rays64 = pc.make_rays(f, np.float64)
    x = rays64[0] + pc.CX
    y = rays64[1] + pc.CY
    out = {}
    for dtype in (np.float64, np.float32):
        rays = rays64.astype(dtype)
        err = {m: [0.0, 0.0] for m in METHODS}
        pair = 0.0
        for psi in psis:
            ur, vr = pc.forward_closed(x, y, psi, f)
            uv = {}
            for m in METHODS:
                op, fn = operator(m, psi, dtype)
                u, v = pc.cylinder_uv(fn(rays, op), dtype(f) if dtype is np.float32 else f)
                u = u.astype(np.float64)
                v = v.astype(np.float64)
                uv[m] = (u, v)
                err[m][0] = max(err[m][0], float(np.abs(u - ur).max()))
                err[m][1] = max(err[m][1], float(np.abs(v - vr).max()))
            for a, b in (("matrix", "quaternion"), ("matrix", "rotor"), ("quaternion", "rotor")):
                pair = max(pair, float(np.abs(uv[a][0] - uv[b][0]).max()), float(np.abs(uv[a][1] - uv[b][1]).max()))
        out[np.dtype(dtype).name] = {"vs_closed_form_px": err, "max_pairwise_px": pair}
    return out


def e2_roundtrip(n=200000, seed=1):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for f in (500.0, 800.0, 1000.0, 1400.0):
        lim = np.arctan(pc.CX / f) * 0.98
        x = pc.CX + f * np.tan(rng.uniform(-lim, lim, n))
        y = rng.uniform(0, pc.H, n)
        psi = rng.uniform(-0.9, 0.9, n)
        u, v = pc.forward_closed(x, y, psi, f)
        xb, yb = pc.inverse_closed(u, v, psi, f)
        worst = max(worst, float(np.abs(xb - x).max()), float(np.abs(yb - y).max()))
    return {"samples_per_f": n, "max_error_px": worst}


def timeit_interleaved(fns, warm=5, reps=60):
    for _ in range(warm):
        for fn in fns.values():
            fn()
    gc.collect()
    ts = {k: [] for k in fns}
    for _ in range(reps):
        for k, fn in fns.items():
            t = time.perf_counter()
            fn()
            ts[k].append((time.perf_counter() - t) * 1000)
    out = {}
    for k, v in ts.items():
        v = np.array(v)
        out[k] = {"mean_ms": float(v.mean()), "std_ms": float(v.std(ddof=1)), "median_ms": float(np.median(v)),
                  "fps": float(1000.0 / v.mean())}
    return out


def e3_timing(src, f=800.0, psi=0.5):
    rays = pc.make_rays(f)
    ops = {m: operator(m, psi, np.float64) for m in METHODS}
    x = rays[0] + pc.CX
    y = rays[1] + pc.CY
    u_base, v_base = pc.forward_closed(x, y, 0.0, f)
    rot = {m: (lambda m=m: ops[m][1](rays, ops[m][0])) for m in METHODS}
    full = {m: (lambda m=m: pc.render(src, rays, f, psi, m)) for m in METHODS}
    full["closed_form_shift"] = lambda: pc.sample(src, u_base + f * psi, v_base)
    out = {"rotation_only": timeit_interleaved(rot), "full_frame": timeit_interleaved(full),
           "scalar_products_per_vector": {"matrix": 9, "quaternion": 32, "rotor": len(pc._RV) + len(pc._PR)}}
    return out


def e4_distortion(fs=(500, 650, 800, 1000, 1400)):
    rows = []
    x = np.arange(pc.W, dtype=np.float64)
    for f in fs:
        u, _ = pc.forward_closed(x, np.full_like(x, pc.CY), 0.0, f)
        _, v_edge = pc.forward_closed(np.array([0.0]), np.array([0.0]), 0.0, f)
        dudx = np.gradient(u, x)
        theta_edge = np.arctan(pc.CX / f)
        rows.append({"f": f,
                     "hfov_deg": float(np.degrees(2 * theta_edge)),
                     "scale_centre": float(dudx[pc.W // 2]),
                     "scale_edge": float(dudx[0]),
                     "edge_over_centre": float(dudx[0] / dudx[pc.W // 2]),
                     "vertical_scale_edge": float(np.cos(theta_edge)),
                     "visible_source_px": float(u[-1] - u[0]),
                     "pan_limit_deg": float(np.degrees((pc.U0 - f * theta_edge) / f))})
    return rows


def click_masks(f, theta_c):
    u0, v0, u1, v1 = pc.BUTTONS["left"]
    uc = (u0 + u1) / 2
    psi = (uc - pc.U0) / f - theta_c
    xs, ys = np.meshgrid(np.arange(pc.W, dtype=np.float64), np.arange(pc.H, dtype=np.float64))
    u, v = pc.forward_closed(xs, ys, psi, f)
    truth = (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
    un = xs + (pc.U0 + f * psi - pc.CX)
    naive = (un >= u0) & (un < u1) & (ys >= v0) & (ys < v1)
    n = 200
    t = np.linspace(0, 1, n, endpoint=False)
    bu = np.concatenate([u0 + (u1 - u0) * t, np.full(n, u1), u1 - (u1 - u0) * t, np.full(n, u0)])
    bv = np.concatenate([np.full(n, v0), v0 + (v1 - v0) * t, np.full(n, v1), v1 - (v1 - v0) * t])
    px, py = pc.inverse_closed(bu, bv, psi, f)
    poly = Path(np.column_stack([px, py]))
    corr = poly.contains_points(np.column_stack([xs.ravel(), ys.ravel()])).reshape(pc.H, pc.W)
    return truth, naive, corr


def metrics(pred, truth):
    inter = int((pred & truth).sum())
    return {"recall": inter / max(int(truth.sum()), 1),
            "precision": inter / max(int(pred.sum()), 1),
            "iou": inter / max(int((pred | truth).sum()), 1)}


def e5_click(fs=(500.0, 800.0, 1400.0), thetas=(0.0, -0.1, -0.2, -0.3, -0.4, -0.5)):
    rows = []
    for f in fs:
        for th in thetas:
            xc = pc.CX + f * np.tan(th)
            if not (80 <= xc <= pc.W - 80):
                continue
            truth, naive, corr = click_masks(f, th)
            rows.append({"f": f, "theta_c": th, "screen_x": float(xc), "visible_px": int(truth.sum()),
                         "naive": metrics(naive, truth), "corrected": metrics(corr, truth)})
    return rows


def figures(src, e4, e5):
    from PIL import Image
    Image.fromarray(src).resize((pc.SRC_W // 2, pc.H // 2), Image.LANCZOS).save("figs/office_source.png")
    f = 800.0
    rays = pc.make_rays(f)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.4))
    panels = [(450.0, 0.0), (800.0, 0.0), (1400.0, 0.0), (800.0, -0.55)]
    for ax, (fp, psi) in zip(axs.ravel(), panels):
        img = pc.render(src, pc.make_rays(fp), fp, psi, "rotor")
        ax.imshow(img)
        ax.set_title(f"f = {fp:.0f} px, pan = {np.degrees(psi):.0f}°", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    fig.savefig("figs/views.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    x = np.arange(pc.W, dtype=np.float64)
    for fp in (500, 800, 1400):
        u, _ = pc.forward_closed(x, np.full_like(x, pc.CY), 0.0, fp)
        ax.plot(x, np.gradient(u, x), label=f"f = {fp} px")
    ax.set_xlabel("Screen x (pixels)")
    ax.set_ylabel("Source pixels per screen pixel")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figs/distortion.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for fp, mk in ((500.0, "o"), (800.0, "s"), (1400.0, "^")):
        rr = [r for r in e5 if r["f"] == fp]
        ax.plot([abs(r["theta_c"]) for r in rr], [r["naive"]["iou"] for r in rr], marker=mk, label=f"naive, f = {fp:.0f}")
    ax.plot([abs(r["theta_c"]) for r in e5 if r["f"] == 800.0], [r["corrected"]["iou"] for r in e5 if r["f"] == 800.0],
            "k--", label="corrected (all f)")
    ax.set_xlabel("Azimuth of the button on screen (rad)")
    ax.set_ylabel("Hit region IoU")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figs/click_iou.png", dpi=200)
    plt.close(fig)


def print_tables(R):
    print("\n=== Table: numerical agreement (max abs. error in source pixels, 41 pan angles, 921,600 pixels) ===")
    for dt, d in R["E1_agreement"].items():
        for m, (eu, ev) in d["vs_closed_form_px"].items():
            print(f"{dt:8s} {m:11s} max|du|={eu:.2e}  max|dv|={ev:.2e}")
        print(f"{dt:8s} max pairwise difference between the three methods = {d['max_pairwise_px']:.2e}")
    print("round trip eq.(11)->(12):", R["E2_roundtrip"])
    print("\n=== Table: distortion versus f ===")
    for r in R["E4_distortion"]:
        print(f"f={r['f']:5.0f}  HFOV={r['hfov_deg']:.1f}  edge/centre={r['edge_over_centre']:.3f}  "
              f"vertical@edge={r['vertical_scale_edge']:.3f}  visible={r['visible_source_px']:.0f}px  pan limit={r['pan_limit_deg']:.1f}")
    print("\n=== Table: click test (f = 800) ===")
    for r in R["E5_click"]:
        if r["f"] == 800.0:
            n, c = r["naive"], r["corrected"]
            print(f"theta={r['theta_c']:+.1f} x={r['screen_x']:.0f}  naive R={n['recall']:.3f} P={n['precision']:.3f} IoU={n['iou']:.3f}   corrected IoU={c['iou']:.4f}")
    print("\n=== Table: timing (ms per frame, mean +- std over 60 frames) ===")
    for part, d in R["E3_timing"].items():
        if isinstance(d, dict) and part != "scalar_products_per_vector":
            for k, v in d.items():
                print(f"{part:14s} {k:18s} {v['mean_ms']:7.2f} +- {v['std_ms']:5.2f}   median {v['median_ms']:7.2f}   {v['fps']:6.1f} FPS")
    print("scalar products per vector:", R["E3_timing"]["scalar_products_per_vector"])
    print("hardware:", R["hardware"])


if __name__ == "__main__":
    RES["hardware"] = hardware()
    src = pc.make_office()
    RES["screen"] = {"W": pc.W, "H": pc.H, "source_width": pc.SRC_W}
    print("E1 agreement ..."); RES["E1_agreement"] = e1_agreement()
    print("E2 round trip ..."); RES["E2_roundtrip"] = e2_roundtrip()
    print("E3 timing ..."); RES["E3_timing"] = e3_timing(src)
    print("E4 distortion ..."); RES["E4_distortion"] = e4_distortion()
    print("E5 click ..."); RES["E5_click"] = e5_click()
    figures(src, RES["E4_distortion"], RES["E5_click"])
    json.dump(RES, open("results.json", "w"), indent=2)
    print_tables(RES)
