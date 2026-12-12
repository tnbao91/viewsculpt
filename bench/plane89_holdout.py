from plane89_cases import emit, tilt, tm, wedge

emit("Reverse", wedge(-0.213))
emit("Block", tilt(tm.creation.box([104, 23, 77]), 11.6))
emit("Diagonal", tilt(tm.creation.box([39, 120, 65]), -18, (0, 0, 1)))
emit("Sphere", tm.creation.icosphere(subdivisions=3, radius=55))
