"""Supply the actual inputs in the same order as the comparator."""

from PIL import Image
from rib54_review import tags
from rib54_run import dst, images

for t in tags:
    im = Image.new("RGB", (960, 192), "#0d1722")
    for j, k in enumerate(["front", "left", "back", "right", "top"]):
        with Image.open(images(t)[k]) as src:
            pic = src.convert("RGBA")
            assert pic.size == (192, 192)
            im.paste(pic, (192 * j, 0), pic.getchannel("A"))
    im.save(dst / f"{t}-inputs.png")
