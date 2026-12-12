from sweep79_check import c, known, root, tags

if __name__ == "__main__":
    c.root = root
    c.edge49_batch.install()
    print(c.viewsculpt.__file__, flush=True)
    for t in known[1:] + tags + known[:1]:
        print(t, flush=True)
        res = c.viewsculpt.reconstruct(
            c.images(t), aligned=True, size=192, estimate_albedo=t == known[0]
        )
        res.save(root / t / "final.glb")
        print(res.report.get("links"), flush=True)
