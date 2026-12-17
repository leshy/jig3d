"""Industrial workshop cabinet — MuJoCo-ready articulated furniture example.

Demonstrates analytic `block` + tubular `cyl` legs, hollow cabinet carcass via `p.cut()`,
chamfered butcher-block worktop (`MujocoHull`), named attachment slots (`p.slot`), and two
MuJoCo-ready articulated joints via `with p.pose(...)`: a swinging hinged door (`hinge`)
and a pull-out tool drawer (`slide`).

Front +Z, up +Y, standing on floor Y = 0, metres.
"""

from jig import *  # noqa: F403

VARIANTS = {
    "workshop_cabinet": {"door_at": 0.0, "drawer_at": 0.0},
    "workshop_cabinet_open": {"door_at": 0.45, "drawer_at": 0.6},
}
LAID = True

W, H, D = 0.90, 0.88, 0.50
LEG_H = 0.14
TOP_T = 0.045
WALL = 0.03


def model(p, door_at: float = 0.0, drawer_at: float = 0.0):
    p.budget(1400)

    # 1. Four tubular steel legs + rubber foot pads (recognized as analytic MujocoCylinders)
    leg_x = W * 0.5 - 0.06
    leg_z = D * 0.5 - 0.06
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            p.put(cyl("y", sx * leg_x, sz * leg_z, 0.026, 0.0, 0.02, n=12), "rubber")
            p.put(cyl("y", sx * leg_x, sz * leg_z, 0.020, 0.02, LEG_H, n=12), "steel")

    # 2. Steel cabinet carcass with hollow front bays carved by p.cut()
    body_h = H - LEG_H - TOP_T
    carcass = p.put(box(-W * 0.5, W * 0.5, LEG_H, LEG_H + body_h, -D * 0.5, D * 0.5 - 0.025), "body")
    # Carve left door bay and right drawer bay, leaving a vertical center divider
    bay_y0 = LEG_H + WALL
    bay_y1 = LEG_H + body_h - WALL
    bay_z0 = -D * 0.5 + WALL
    bay_z1 = D * 0.5
    p.cut(box(-W * 0.5 + WALL, -WALL * 0.5, bay_y0, bay_y1, bay_z0, bay_z1), role="slate")
    p.cut(box(WALL * 0.5, W * 0.5 - WALL, bay_y0, bay_y1, bay_z0, bay_z1), role="slate")

    # 3. Chamfered timber worktop overhanging slightly for a realistic silhouette
    top_y = LEG_H + body_h + TOP_T * 0.5
    worktop = p.put(
        block(W + 0.04, TOP_T, D + 0.04).chamfer(0.008).move(0.0, top_y, -(D + 0.04) * 0.5),
        "wood",
    )

    # 4. Left articulated swinging cabinet door (hinged along left vertical edge, opens +105 deg outward)
    door_x0 = -W * 0.5 + 0.015
    door_x1 = -0.01
    door_y0 = LEG_H + 0.015
    door_y1 = LEG_H + body_h - 0.015
    door_z0 = D * 0.5 - 0.025
    door_z1 = D * 0.5
    hinge_line = ((door_x0, door_y0, door_z1), (door_x0, door_y1, door_z1))
    with p.pose("door", hinge=hinge_line, turn=(0.0, -105.0), at=door_at):
        door = p.put(box(door_x0, door_x1, door_y0, door_y1, door_z0, door_z1), "panel")
        # Vertical bar handle near right edge of door
        hx = door_x1 - 0.045
        hy = 0.5 * (door_y0 + door_y1)
        p.put(cyl("z", hx, hy + 0.06, 0.007, door_z1, door_z1 + 0.028, n=10), "trim")
        p.put(cyl("z", hx, hy - 0.06, 0.007, door_z1, door_z1 + 0.028, n=10), "trim")
        p.put(cyl("y", hx, door_z1 + 0.028, 0.009, hy - 0.075, hy + 0.075, n=10), "trim")

    # 5. Right articulated pull-out drawer (slides +0.32 m forward along +Z)
    dr_x0 = 0.01
    dr_x1 = W * 0.5 - 0.015
    dr_y0 = LEG_H + body_h * 0.45
    dr_y1 = LEG_H + body_h - 0.015
    with p.pose("drawer", slide=(0.0, 0.0, 0.32), at=drawer_at):
        # Drawer faceplate + tray box
        p.put(box(dr_x0, dr_x1, dr_y0, dr_y1, door_z0, door_z1), "accent")
        p.put(box(dr_x0 + 0.025, dr_x1 - 0.025, dr_y0 + 0.015, dr_y1 - 0.025, bay_z0 + 0.02, door_z0), "panel2")
        # Horizontal bar pull
        dcx = 0.5 * (dr_x0 + dr_x1)
        dcy = 0.5 * (dr_y0 + dr_y1)
        p.put(cyl("z", dcx - 0.065, dcy, 0.007, door_z1, door_z1 + 0.028, n=10), "trim")
        p.put(cyl("z", dcx + 0.065, dcy, 0.007, door_z1, door_z1 + 0.028, n=10), "trim")
        p.put(cyl("x", dcy, door_z1 + 0.028, 0.009, dcx - 0.08, dcx + 0.08, n=10), "trim")

    # Lower right fixed storage panel below the drawer
    p.put(box(dr_x0, dr_x1, door_y0, dr_y0 - 0.015, door_z0, door_z1), "panel")

    # 6. Named attachment slots for downstream sim/scene placement
    p.slot("top", worktop.face("top"))
    p.slot("front", carcass.face("front"))
