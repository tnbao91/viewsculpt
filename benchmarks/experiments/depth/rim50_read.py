import numpy as np
from edge49_case import images, viewsculpt
from rim50_cases import names, root
from scipy import ndimage as nd


def detect(vs):
    v = vs[0]
    g = v.rgb.mean(2)
    flat = nd.binary_erosion(v.mask) & (
        nd.maximum_filter(g, 3) - nd.minimum_filter(g, 3) < 1
    )
    labels, n = nd.label(flat)
    side = next(v for v in vs if v.name == "left").mask
    for i in range(1, n + 1):
        y, x = np.where(labels == i)
        if (
            len(x) < 500
            or min(np.ptp(x), np.ptp(y)) < 20
            or len(x) < 0.88 * (np.ptp(x) + 1) * (np.ptp(y) + 1)
        ):
            continue
        rows = np.arange(y.min(), y.max() + 1)
        z = 96 - side[rows, ::-1].argmax(1)
        ok = np.ones(len(rows), bool)
        for _ in range(4):
            a, b = np.polyfit(-rows[ok], z[ok], 1)
            ok = abs(z - (b - rows * a)) < 0.8
            if ok.mean() < 0.7:
                break
        if ok.mean() < 0.7:
            continue
        xc = (x.min() + x.max()) / 2
        profile = np.median(
            g[y.max() : y.max() + 24, abs(np.arange(len(g)) - xc) < np.ptp(x) * 0.27],
            axis=1,
        )
        yield (
            np.rad2deg(np.arctan(a)),
            b,
            profile,
            xc,
            y.max(),
            (x.min(), x.max(), y.min(), y.max()),
        )


def read(tag):
    files = (
        images(tag)
        if not tag.startswith("p") or tag == "pad"
        else {k: root / tag / f"{k}.png" for k in names}
    )
    return viewsculpt.prepare(files, 192, aligned=True)


if __name__ == "__main__":
    for t in ["console", "radio", "pad", "shallow", "deep", "raised"] + [
        "p" + str(i) for i in range(12)
    ]:
        for a, b, p, xc, row, rect in detect(read(t)):
            print(t, round(a, 1), row, p.round().astype(int)[:20])


def depth(a, p, base=90, peak=200):
    a = np.deg2rad(a)
    if not 0.14 < a < 0.58 or len(p) < 12:
        return
    j = np.argmax(p[:11])
    if j < 3 or p[j] - p[0] < 20:
        return
    k = np.flatnonzero(p[j:] < p[0] + 3)
    if not len(k):
        return
    end = j + k[0]
    if end - j < 3:
        return
    h = p[: end + 1]
    j2 = np.argmax(h[j + 2 :]) + j + 2
    if h[j2] - h[j:j2].min() < 3:
        return
    phi = np.arccos(np.clip((h - base) / (peak - base), -1, 1))
    beta = phi[0] - a
    theta = beta - phi
    theta[j + 1 : j2] = beta + phi[j + 1 : j2]
    theta[[j, j2]] = beta
    theta = np.clip(theta, -a, np.pi / 2 - a)
    return (np.tan(theta) * np.cos(a) + np.sin(a)).sum(), j, j2, theta
