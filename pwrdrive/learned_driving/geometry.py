"""Numba geometry shared by the simulator and the baseline: square-bumper separation tests
and shortest paths around fixed structures."""

from __future__ import annotations

import math

from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy")


@njit
def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@njit
def clip(x, lo, hi):
    return min(max(x, lo), hi)


@njit
def boundary_gap(F, x, y, yaw, half):
    """Gap from a square's outline to the field boundary; negative when outside."""
    c, s = math.cos(yaw), math.sin(yaw)
    gap = 1e9
    for k in range(F.bound.shape[0]):
        nx, ny = F.bound[k, 0], F.bound[k, 1]
        reach = half * (abs(nx * c + ny * s) + abs(ny * c - nx * s))
        gap = min(gap, F.bound[k, 2] - nx * x - ny * y - reach)
    return gap


@njit
def obstacle_gap(F, o, x, y, yaw, half):
    """Separating-axis gap between a square and obstacle `o`; negative means overlap.

    Positive values are a lower bound on the true distance, exact for face contact.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    gap = -1e9
    lo1 = lo2 = 1e9
    hi1 = hi2 = -1e9
    for k in range(F.poly_n[o]):
        nx, ny = F.poly_h[o, k, 0], F.poly_h[o, k, 1]
        reach = half * (abs(nx * c + ny * s) + abs(ny * c - nx * s))
        gap = max(gap, nx * x + ny * y - F.poly_h[o, k, 2] - reach)
        dx, dy = F.poly_v[o, k, 0] - x, F.poly_v[o, k, 1] - y
        a, b = dx * c + dy * s, dy * c - dx * s
        lo1, hi1 = min(lo1, a), max(hi1, a)
        lo2, hi2 = min(lo2, b), max(hi2, b)
    return max(gap, lo1 - half, -hi1 - half, lo2 - half, -hi2 - half)


@njit
def structure_gap(F, x, y, yaw, half):
    gap = boundary_gap(F, x, y, yaw, half)
    for o in range(F.poly_n.shape[0]):
        gap = min(gap, obstacle_gap(F, o, x, y, yaw, half))
    return gap


@njit
def zone_gap(F, z, x, y, yaw, half):
    """`obstacle_gap` for zone `z`."""
    c, s = math.cos(yaw), math.sin(yaw)
    gap = -1e9
    lo1 = lo2 = 1e9
    hi1 = hi2 = -1e9
    for k in range(F.zone_n[z]):
        nx, ny = F.zone_h[z, k, 0], F.zone_h[z, k, 1]
        reach = half * (abs(nx * c + ny * s) + abs(ny * c - nx * s))
        gap = max(gap, nx * x + ny * y - F.zone_h[z, k, 2] - reach)
        dx, dy = F.zone_v[z, k, 0] - x, F.zone_v[z, k, 1] - y
        a, b = dx * c + dy * s, dy * c - dx * s
        lo1, hi1 = min(lo1, a), max(hi1, a)
        lo2, hi2 = min(lo2, b), max(hi2, b)
    return max(gap, lo1 - half, -hi1 - half, lo2 - half, -hi2 - half)


@njit
def closed_zone_gap(F, x, y, yaw, half):
    """Gap to the nearest bump our robot may not drive onto; 1e9 where it may cross them."""
    gap = 1e9
    if F.bump_mps <= 0.0:
        for z in range(F.zone_n.shape[0]):
            gap = min(gap, zone_gap(F, z, x, y, yaw, half))
    return gap


@njit
def keepout_gap(F, x, y, yaw, half):
    """`structure_gap` with the bumps our robot may not cross counted as structures."""
    return min(structure_gap(F, x, y, yaw, half), closed_zone_gap(F, x, y, yaw, half))


@njit
def in_zone(F, z, x, y):
    for k in range(F.zone_n[z]):
        if F.zone_h[z, k, 0] * x + F.zone_h[z, k, 1] * y > F.zone_h[z, k, 2]:
            return False
    return True


@njit
def in_lane(F, k, x, y):
    """Whether (x, y) is on lane `k`, where a centre square to the passage clears its faces."""
    b = F.lane[k]
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


@njit
def in_lane_box(F, k, x, y):
    """Whether (x, y) is between lane `k`'s faces or on the lane past their ends."""
    b = F.lane[k]
    return b[4] <= x <= b[6] and b[5] <= y <= b[7]


@njit
def passage_box(F, k):
    """(x lo, y lo, x hi, y hi) of passage `k` between its faces, without the lane's run-outs."""
    b = F.lane[k]
    rx = b[8] if b[2] - b[0] >= b[3] - b[1] else 0.0
    ry = b[8] - rx
    return b[4] + rx, b[5] + ry, b[6] - rx, b[7] - ry


@njit
def box_span(x_lo, y_lo, x_hi, y_hi, x0, y0, x1, y1):
    """The part (t0, t1) of the segment inside the box; empty if t0 >= t1."""
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for k in range(4):
        if k == 0:
            p, q = -dx, x0 - x_lo
        elif k == 1:
            p, q = dx, x_hi - x0
        elif k == 2:
            p, q = -dy, y0 - y_lo
        else:
            p, q = dy, y_hi - y0
        if p == 0.0:
            if q < 0.0:
                return 1.0, 0.0
        elif p < 0.0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return t0, t1


@njit
def in_passage(F, k, x, y):
    """Whether (x, y) is between passage `k`'s faces, not on the lane past their ends."""
    b = F.lane[k]
    rx = b[8] if b[2] - b[0] >= b[3] - b[1] else 0.0
    ry = b[8] - rx
    return b[4] + rx <= x <= b[6] - rx and b[5] + ry <= y <= b[7] - ry


@njit
def robot_gap(x0, y0, yaw0, h0, x1, y1, yaw1, h1):
    """Separating-axis gap between two squares; negative means overlap."""
    dx, dy = x1 - x0, y1 - y0
    c0, s0, c1, s1 = math.cos(yaw0), math.sin(yaw0), math.cos(yaw1), math.sin(yaw1)
    spread = abs(c0 * c1 + s0 * s1) + abs(s0 * c1 - c0 * s1)
    e0 = h0 + h1 * spread
    e1 = h1 + h0 * spread
    return max(
        abs(dx * c0 + dy * s0) - e0,
        abs(dy * c0 - dx * s0) - e0,
        abs(dx * c1 + dy * s1) - e1,
        abs(dy * c1 - dx * s1) - e1,
    )


@njit
def closest_on_obstacle(F, o, x, y):
    """Vector from (x, y) to the nearest point of obstacle `o`."""
    best, bx, by = 1e18, 0.0, 0.0
    n = F.poly_n[o]
    for k in range(n):
        ax, ay = F.poly_v[o, k, 0], F.poly_v[o, k, 1]
        ex = F.poly_v[o, (k + 1) % n, 0] - ax
        ey = F.poly_v[o, (k + 1) % n, 1] - ay
        t = clip(((x - ax) * ex + (y - ay) * ey) / (ex * ex + ey * ey), 0.0, 1.0)
        dx, dy = ax + t * ex - x, ay + t * ey - y
        d = dx * dx + dy * dy
        if d < best:
            best, bx, by = d, dx, dy
    return bx, by


@njit
def ray_distance(F, x, y, ux, uy, reach):
    best = reach
    for k in range(F.edges.shape[0]):
        ax, ay = F.edges[k, 0] - x, F.edges[k, 1] - y
        ex, ey = F.edges[k, 2] - F.edges[k, 0], F.edges[k, 3] - F.edges[k, 1]
        den = ux * ey - uy * ex
        if abs(den) < 1e-12:
            continue
        t = (ax * ey - ay * ex) / den
        if 0.0 <= t < best and 0.0 <= (ax * uy - ay * ux) / den <= 1.0:
            best = t
    return best


@njit
def body_cast(F, x, y, yaw, half, ux, uy, reach):
    """How far a square can slide along the unit vector (ux, uy) before its outline meets a
    wall or structure, capped at `reach`; 0 if it already does. Unlike a ray from the centre,
    this sees anything in the band the whole bumper sweeps, however thin."""
    c, s = math.cos(yaw), math.sin(yaw)
    best = reach
    for k in range(F.bound.shape[0]):
        nx, ny = F.bound[k, 0], F.bound[k, 1]
        du = nx * ux + ny * uy
        if du > 1e-12:
            room = (
                F.bound[k, 2]
                - nx * x
                - ny * y
                - half * (abs(nx * c + ny * s) + abs(ny * c - nx * s))
            )
            best = min(best, max(room / du, 0.0))
    return _cast_polygons(F.poly_v, F.poly_h, F.poly_n, x, y, c, s, half, ux, uy, best)


@njit
def keepout_cast(F, x, y, yaw, half, ux, uy, reach):
    """`body_cast` with the bumps our robot may not cross counted as structures."""
    best = body_cast(F, x, y, yaw, half, ux, uy, reach)
    if F.bump_mps > 0.0:
        return best
    c, s = math.cos(yaw), math.sin(yaw)
    return _cast_polygons(F.zone_v, F.zone_h, F.zone_n, x, y, c, s, half, ux, uy, best)


@njit
def _cast_polygons(pv, ph, pn, x, y, c, s, half, ux, uy, best):
    for o in range(pn.shape[0]):
        n = pn[o]
        t_in, t_out = -1e18, 1e18
        for k in range(n + 4):
            if k < n:
                nx, ny = ph[o, k, 0], ph[o, k, 1]
                off = ph[o, k, 2] + half * (abs(nx * c + ny * s) + abs(ny * c - nx * s))
            else:
                q = k - n
                nx, ny = (c, s) if q % 2 == 0 else (-s, c)
                if q >= 2:
                    nx, ny = -nx, -ny
                off = -1e18
                for v in range(n):
                    off = max(off, nx * pv[o, v, 0] + ny * pv[o, v, 1])
                off += half
            a = nx * x + ny * y - off
            du = nx * ux + ny * uy
            if abs(du) < 1e-12:
                if a > 0.0:
                    t_in, t_out = 1.0, 0.0
                    break
                continue
            t = -a / du
            if du < 0.0:
                t_in = max(t_in, t)
            else:
                t_out = min(t_out, t)
        if t_in <= t_out and t_out >= 0.0:
            best = min(best, max(t_in, 0.0))
    return best


@njit
def nearest_lane(F, x, y):
    """(lane, distance) of the lane whose band, run-outs included, is nearest to (x, y); lane
    -1 on a field without lanes."""
    best, at = 1e18, -1
    for k in range(F.lane.shape[0]):
        b = F.lane[k]
        dx = max(b[0] - x, 0.0, x - b[2])
        dy = max(b[1] - y, 0.0, y - b[3])
        d = math.hypot(dx, dy)
        if d < best:
            best, at = d, k
    return at, best


@njit
def push_to_free(F, x, y, radius):
    """Nearest-face projection of a point out of every obstacle grown by the route radius
    and into the boundary shrunk by `radius`. A point on a lane stays; one between a passage's
    faces goes onto its lane instead."""
    for k in range(F.lane.shape[0]):
        if in_lane(F, k, x, y):
            return x, y
        if in_passage(F, k, x, y):
            b = F.lane[k]
            return clip(x, b[0], b[2]), clip(y, b[1], b[3])
    at_x, at_y = x, y
    for _ in range(4):
        moved = False
        for o in range(F.grown_n.shape[0]):
            worst, at = -1e9, 0
            for k in range(F.grown_n[o]):
                d = F.grown_h[o, k, 0] * x + F.grown_h[o, k, 1] * y - F.grown_h[o, k, 2]
                if d > worst:
                    worst, at = d, k
            if worst < 0.0:
                x += F.grown_h[o, at, 0] * (0.005 - worst)
                y += F.grown_h[o, at, 1] * (0.005 - worst)
                moved = True
        for k in range(F.bound.shape[0]):
            over = F.bound[k, 0] * x + F.bound[k, 1] * y - F.bound[k, 2] + radius
            if over > 1e-9:
                x -= F.bound[k, 0] * over
                y -= F.bound[k, 1] * over
                moved = True
        if not moved:
            return x, y
    if F.gap.shape[0] and not _free(F, x, y, radius):
        for k in range(F.gap.shape[0]):
            g = F.gap[k]
            beside = g[0] - g[6] < at_x < g[2] + g[6]
            if beside and g[1] - g[8] < at_y < g[3] + g[8]:
                return g[7], _gap_end(g, at_y)
    if F.lane.shape[0] or F.zone_n.shape[0] or _free(F, x, y, radius):
        return x, y
    # In a pocket narrower than twice the radius, such as a 2026 trench opening on a field read
    # without its lanes and bumps (version 4's), the projections undo each other; take the
    # nearest free point instead. Fields with either route as the trench lanes were made to.
    for ring in range(1, 61):
        r = 0.05 * ring
        for k in range(24):
            a = 2.0 * math.pi * k / 24
            cx, cy = x + r * math.cos(a), y + r * math.sin(a)
            if _free(F, cx, cy, radius):
                return cx, cy
    return x, y


@njit
def _gap_end(g, y):
    return g[3] + g[8] if 2.0 * y >= g[1] + g[3] else g[1] - g[8]


@njit
def in_gap(F, x, y):
    for k in range(F.gap.shape[0]):
        g = F.gap[k]
        if g[0] <= x <= g[2] and g[1] - g[6] < y < g[3] + g[6]:
            return True
    return False


@njit
def out_of_gap(F, x, y, cost, wx, wy):
    """(cost, waypoint) of a route that starts at (x, y) toward (wx, wy), led straight out of the
    nearer end first if (x, y) is in a gap and the way there would run into the gap's structure."""
    for k in range(F.gap.shape[0]):
        g = F.gap[k]
        if not (g[0] <= x <= g[2] and g[1] - g[6] < y < g[3] + g[6]):
            continue
        ey = _gap_end(g, y)
        mouth = g[3] + g[6] if ey > y else g[1] - g[6]
        px = wx
        if (wy - mouth) * (ey - y) > 0.0:
            px = x + (mouth - y) / (wy - y) * (wx - x)
        elif (wy - y) * (ey - y) < 0.0:
            px = math.inf
        if g[0] + g[6] <= px <= g[2] - g[6]:
            return cost, wx, wy
        ex = clip(x, g[4], g[5])
        cost += math.hypot(ex - x, ey - y) + math.hypot(wx - ex, wy - ey)
        return cost - math.hypot(wx - x, wy - y), ex, ey
    return cost, wx, wy


@njit
def _free(F, x, y, radius):
    for k in range(F.bound.shape[0]):
        if F.bound[k, 0] * x + F.bound[k, 1] * y - F.bound[k, 2] + radius > 1e-6:
            return False
    for o in range(F.grown_n.shape[0]):
        inside = True
        for k in range(F.grown_n[o]):
            if F.grown_h[o, k, 0] * x + F.grown_h[o, k, 1] * y - F.grown_h[o, k, 2] >= 0.0:
                inside = False
                break
        if inside:
            return False
    return True


@njit
def line_free(F, x0, y0, x1, y1):
    return line_free_shut(F, x0, y0, x1, y1, -1)


@njit
def line_free_shut(F, x0, y0, x1, y1, shut):
    """`line_free` with passage `shut` closed: nothing crosses it between its faces. -1 closes
    none."""
    if shut >= 0:
        lo_x, lo_y, hi_x, hi_y = passage_box(F, shut)
        t0, t1 = box_span(lo_x, lo_y, hi_x, hi_y, x0, y0, x1, y1)
        if t0 < t1:
            return False
    for o in range(F.grown_n.shape[0]):
        t0, t1 = 0.0, 1.0
        for k in range(F.grown_n[o]):
            h0 = F.grown_h[o, k, 0]
            h1 = F.grown_h[o, k, 1]
            h2 = F.grown_h[o, k, 2]
            a = h0 * x0 + h1 * y0 - h2
            b = h0 * x1 + h1 * y1 - h2
            if a >= 0.0 and b >= 0.0:
                t1 = -1.0
                break
            if a > 0.0:
                t0 = max(t0, a / (a - b))
            elif b > 0.0:
                t1 = min(t1, a / (a - b))
        if t0 < t1 and (F.lane.shape[0] == 0 or not _on_lanes(F, x0, y0, x1, y1, t0, t1, shut)):
            return False
    return True


@njit
def _lane_span(b, x0, y0, x1, y1):
    """The part (t0, t1) of the segment on lane band `b`; empty if t0 >= t1."""
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for k in range(4):
        if k == 0:
            p, q = -dx, x0 - b[0]
        elif k == 1:
            p, q = dx, b[2] - x0
        elif k == 2:
            p, q = -dy, y0 - b[1]
        else:
            p, q = dy, b[3] - y0
        if p == 0.0:
            if q < 0.0:
                return 1.0, 0.0
        elif p < 0.0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return t0, t1


@njit
def _on_lanes(F, x0, y0, x1, y1, t0, t1, shut):
    """Whether the part (t0, t1) of the segment runs wholly along lanes other than `shut`."""
    at = t0
    for _ in range(F.lane.shape[0]):
        for k in range(F.lane.shape[0]):
            if k == shut:
                continue
            s0, s1 = _lane_span(F.lane[k], x0, y0, x1, y1)
            if s0 < s1 and s0 <= at + 1e-9 and s1 > at:
                at = s1
    return at >= t1 - 1e-9


@njit
def _zone_inside(F, z, x0, y0, x1, y1):
    """Length of the segment inside zone `z`."""
    t0, t1 = 0.0, 1.0
    for k in range(F.zone_n[z]):
        h0, h1, h2 = F.zone_h[z, k, 0], F.zone_h[z, k, 1], F.zone_h[z, k, 2]
        a = h0 * x0 + h1 * y0 - h2
        b = h0 * x1 + h1 * y1 - h2
        if a >= 0.0 and b >= 0.0:
            return 0.0
        if a > 0.0:
            t0 = max(t0, a / (a - b))
        elif b > 0.0:
            t1 = min(t1, a / (a - b))
    return max(t1 - t0, 0.0) * math.hypot(x1 - x0, y1 - y0)


@njit
def leg_cost(F, x0, y0, x1, y1):
    """Route cost of a straight leg, metres at `F.route_mps`: its length, plus what the bumps on
    it cost a robot that crosses them at `F.bump_mps` (`field.bump_extra`)."""
    d = math.hypot(x1 - x0, y1 - y0)
    if F.bump_mps > 0.0:
        v, cap = F.route_mps, F.bump_mps
        for z in range(F.zone_n.shape[0]):
            inside = _zone_inside(F, z, x0, y0, x1, y1)
            if inside > 0.0 and cap < v:
                d += inside * (v / cap - 1.0) + (v - cap) ** 2 / F.route_accel
    return d


@njit
def route_table(F, gx, gy, table):
    """Fill `table` with each routing node's shortest distance to the goal."""
    route_table_shut(F, -1, gx, gy, table)


@njit
def route_table_shut(F, shut, gx, gy, table):
    """`route_table` with lane `shut` closed (`FieldArrays.nav_shut`); -1 closes none."""
    px, py = push_to_free(F, gx, gy, F.route_radius)
    m = F.nav.shape[0]
    d = F.nav_d if shut < 0 else F.nav_shut[shut]
    table[:] = 1e9
    for j in range(m):
        if line_free_shut(F, F.nav[j, 0], F.nav[j, 1], px, py, shut):
            c = leg_cost(F, F.nav[j, 0], F.nav[j, 1], gx, gy)
            for i in range(m):
                table[i] = min(table[i], d[i, j] + c)


@njit
def route(F, table, x, y, gx, gy):
    """(route cost, waypoint x, waypoint y) from a point to the goal `table` was built for.

    Either end may lie inside the grown obstacles (a robot beside a structure). Visibility
    is then judged from its projection into free space while lengths use the true point,
    which keeps the path length continuous and zero at the goal.
    """
    return route_shut(F, -1, table, x, y, gx, gy)


@njit
def route_shut(F, shut, table, x, y, gx, gy):
    """`route` with lane `shut` closed, on a table `route_table_shut` built for it. Where no
    route is left the cost is 1e9 or more."""
    cost, wx, wy = _route_shut(F, shut, table, x, y, gx, gy)
    return out_of_gap(F, x, y, cost, wx, wy)


@njit
def _route_shut(F, shut, table, x, y, gx, gy):
    px, py = push_to_free(F, x, y, F.route_radius)
    qx, qy = push_to_free(F, gx, gy, F.route_radius)
    if line_free_shut(F, px, py, qx, qy, shut):
        return leg_cost(F, x, y, gx, gy), gx, gy
    best, at = 1e18, -1
    for i in range(F.nav.shape[0]):
        away = leg_cost(F, x, y, F.nav[i, 0], F.nav[i, 1])
        if away + table[i] < best and line_free_shut(F, px, py, F.nav[i, 0], F.nav[i, 1], shut):
            best, at = away + table[i], i
    if at < 0:
        if shut >= 0:
            return 1e9, gx, gy
        return leg_cost(F, x, y, gx, gy), gx, gy
    if math.hypot(F.nav[at, 0] - x, F.nav[at, 1] - y) < 0.05:
        # Standing on the node: aim at its successor, or the waypoint direction is noise.
        for j in range(F.nav.shape[0]):
            step = leg_cost(F, F.nav[at, 0], F.nav[at, 1], F.nav[j, 0], F.nav[j, 1])
            if step > 0.05 and abs(step + table[j] - table[at]) < 1e-9:
                if F.lane.shape[0]:
                    return (best, *_lane_middle(F, px, py, F.nav[j, 0], F.nav[j, 1]))
                return best, F.nav[j, 0], F.nav[j, 1]
        return best, gx, gy
    wx, wy = F.nav[at, 0], F.nav[at, 1]
    if F.lane.shape[0]:
        wx, wy = _lane_middle(F, px, py, wx, wy)
    return best, wx, wy


@njit
def _lane_middle(F, x, y, wx, wy):
    """A waypoint at the end of the lane (x, y) is on, moved across to the lane's middle: the
    lane's corners are where routes join it, not a line to drive along."""
    for k in range(F.lane.shape[0]):
        if in_lane(F, k, x, y) and in_lane(F, k, wx, wy):
            b = F.lane[k]
            if b[2] - b[0] >= b[3] - b[1]:
                return wx, 0.5 * (b[1] + b[3])
            return 0.5 * (b[0] + b[2]), wy
    return wx, wy
