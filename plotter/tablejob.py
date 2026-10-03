"""Handwritten table on squared paper: wraps cell text with hyphenation into column widths,
draws ruled borders along grid lines. Page coords in mm: x right, y down, (0,0) = top-left grid
node of the table. Rendering preview on a grid page, and pen paths for the plotter."""
import numpy as np
import handjob as HJ

CELL = 5.0


def wrap(text, width_mm, xh, seed, margin=1.5):
    """-> list of line texts that fit width_mm (hyphenation like handjob.fill_lines)."""
    words = text.split(); out = []; s = seed; width_mm -= margin
    while words:
        cur = []
        while words:
            trial = " ".join(cur + [words[0]])
            if HJ.width_mm(HJ.render_line(trial, s, xh=xh)) <= width_mm:
                cur.append(words.pop(0)); continue
            w = words[0]; best = None
            for i in HJ.hyph_points(w):
                if HJ.width_mm(HJ.render_line(" ".join(cur + [w[:i] + "-"]), s, xh=xh)) <= width_mm:
                    best = i
            if best:
                cur.append(w[:best] + "-"); words[0] = w[best:]
            break
        if not cur:
            cur.append(words.pop(0))
        out.append(" ".join(cur)); s += 1
    return out


def table(rows, cols_cells, xh=2.0, row_pitch_cells=1, pad_mm=1.0, seed=21, title=None):
    """rows: list of lists of cell texts (first row = header). Returns (paths, height_mm, row_tops).
    Text baselines sit 0.25 cell above the grid line below them (letters fill the cell)."""
    paths = []; xs = np.cumsum([0] + list(cols_cells)) * CELL
    y = 0.0; tops = []; s = seed
    if title:
        st = HJ.render_line(title, s, xh=xh * 1.15); w = HJ.width_mm(st)
        x0 = (xs[-1] - w) / 2
        paths += [np.stack([p[:, 0] + x0, p[:, 1] + 1.0 * CELL - 1.2], 1) for p in st]
        y = 2 * CELL
    for r, row in enumerate(rows):
        tops.append(y)
        cell_lines = [wrap(t, (xs[c + 1] - xs[c]) - 2 * pad_mm, xh, s + 13 * c) for c, t in enumerate(row)]
        n = max(len(L) for L in cell_lines)
        for c, L in enumerate(cell_lines):
            for i, t in enumerate(L):
                st = HJ.render_line(t, s + 13 * c + i, xh=xh)
                base = y + (i + 1) * row_pitch_cells * CELL - 1.3
                paths += [np.stack([p[:, 0] + xs[c] + pad_mm, p[:, 1] + base], 1) for p in st]
        y += n * row_pitch_cells * CELL
        s += 101
    tops.append(y)
    # borders along grid lines
    for yy in tops:
        paths.append(np.float32([[xs[0], yy], [xs[-1], yy]]))
    for xx in xs:
        paths.append(np.float32([[xx, tops[0]], [xx, tops[-1]]]))
    return paths, y, tops


def preview(paths, fn, w_cells=34, h_cells=41, ox_cells=2, oy_cells=2, k=10, pen=2):
    import cv2
    W, H = w_cells * CELL * k, h_cells * CELL * k
    im = np.full((int(H), int(W), 3), 252, np.uint8)
    for i in range(w_cells + 1):
        cv2.line(im, (int(i * CELL * k), 0), (int(i * CELL * k), int(H)), (230, 205, 175), 1)
    for j in range(h_cells + 1):
        cv2.line(im, (0, int(j * CELL * k)), (int(W), int(j * CELL * k)), (230, 205, 175), 1)
    for p in paths:
        q = np.int32((p + np.float32([ox_cells * CELL, oy_cells * CELL])) * k)
        cv2.polylines(im, [q], False, (150, 50, 20), pen, cv2.LINE_AA)
    cv2.imwrite(fn, im)
