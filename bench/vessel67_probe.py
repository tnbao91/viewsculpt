from vessel67_cases import cases, images, viewsculpt

from viewsculpt.revolution import profile
from viewsculpt.vessel import fit, frustum

for t in ["cup", *cases]:
    vs = viewsculpt.prepare(images(t), 192, aligned=True)
    params = frustum(profile(vs)[1])
    info = {}
    try:
        fit(vs, params, info)
    except ValueError as e:
        print(t, e)
    print(t, params, info, flush=True)
