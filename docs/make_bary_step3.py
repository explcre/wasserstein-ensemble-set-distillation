"""Reproduce the geometry in panel 3 of #baryLadder, in local SVG units."""
from itertools import permutations
from math import dist, hypot

# Number each student's cells from top to bottom.
A = [(49, 49), (116, 54), (22, 57), (77, 65), (176, 67), (141, 84)]
B = [(158, 98), (120, 123), (143, 132), (65, 138), (84, 151), (49, 158)]


def cost(order):
    return sum((x - B[j][0])**2 + (y - B[j][1])**2
               for (x, y), j in zip(A, order))


def centroid(points):
    return tuple(sum(axis) / len(points) for axis in zip(*points))


def padded_hull(points, pad=10):
    """Offset each edge of the convex hull and round the corners."""
    def chain(points):
        hull = []
        for x, y in points:
            while len(hull) >= 2:
                (a, b), (c, d) = hull[-2:]
                if (c - a) * (y - b) > (d - b) * (x - a):
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]

    hull = chain(sorted(points)) + chain(sorted(points, reverse=True))
    edges = []
    for (x, y), (u, v) in zip(hull, hull[1:] + hull[:1]):
        scale = pad / hypot(u - x, v - y)
        dx, dy = (v - y) * scale, (x - u) * scale
        edges.append(f'{x+dx:.2f} {y+dy:.2f}L{u+dx:.2f} {v+dy:.2f}')
    edges.append(edges[0].split('L')[0])
    return 'M' + f'A{pad} {pad} 0 0 1 '.join(edges) + 'Z'


if __name__ == '__main__':
    scores = [(cost(order), order) for order in permutations(range(len(B)))]
    total, best = min(scores)
    print(f'{len(scores)} permutations, minimum total squared distance = {total}')
    midpoints = []
    for i, j in enumerate(best):
        x, y = A[i]
        u, v = B[j]
        midpoints.append(((x + u) / 2, (y + v) / 2))
        print(f'A{i+1}–B{j+1}: M{x} {y}L{u} {v}, midpoint {midpoints[-1]}')
    mid, pooled = centroid(midpoints), centroid(A + B)
    assert dist(mid, pooled) < 1e-9
    print(f'PASS: midpoint centroid {mid} = mixture centroid {pooled} (tol 1e-9)')
    print('Padded hull:', padded_hull(A + B))
