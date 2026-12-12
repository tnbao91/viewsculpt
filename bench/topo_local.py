import sys

from topo_probe import euler, field, nd, np


def nearby(a):
    i = tuple(np.where(abs(a) < 0.24))
    centers = np.column_stack(i)
    g = np.stack(
        [
            (a[tuple((centers + d).T)] - a[tuple((centers - d).T)]) / 2
            for d in np.eye(3, dtype=int)
        ],
        1,
    )
    grad = np.linalg.norm(g, axis=1)
    return centers[grad < 0.32]


def patches(a):
    centers = nearby(a)
    if not len(centers):
        return
    print("count", len(centers))

    b = nd.gaussian_filter(a, 0.5)
    seen = set()
    for center in centers:
        ij = tuple(slice(i - 5, i + 6) for i in center)
        x = a[ij].copy()
        if x.shape != (11, 11, 11):
            continue
        y = x.copy()
        y[3:8, 3:8, 3:8] = b[ij][3:8, 3:8, 3:8]
        if min(x.max(), y.max()) <= 0 or max(x.min(), y.min()) >= 0:
            continue
        d = euler(y) - euler(x)
        if d and not any(np.linalg.norm(center - p) < 4 for p in seen):
            seen.add(tuple(center))
            print(
                "patch",
                center,
                d,
                "f",
                round(a[tuple(center)], 3),
                "delta",
                np.sum((x > 0) != (y > 0)),
                "slice",
                x[5, 3:8, 3:8].round(2),
            )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        a = field(tag)
        print(tag)
        patches(a)
