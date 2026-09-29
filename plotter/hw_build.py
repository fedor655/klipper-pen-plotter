"""Build (words, labels) for a high-res page from line transcriptions."""
import os, pickle
import hw_grid as HG, hw_extract as HX, hw_lines as HLN, hw_words as HW


def build_page(pg, verbose=True):
    cfg = HLN.PAGES[pg]
    im, fn = HG.load_hr(pg); rim, sc, info = HG.rectify(im)
    bases, _ = HG.text_lines(sc, x_range=cfg["x_range"])
    LM = HG.line_masks(sc, bases, x_range=cfg["x_range"])
    S = [HG.strip_from_mask(pm, b) for pm, b in zip(LM, bases)]
    words, labels, bad = {}, {}, []
    for r, (m, txt) in enumerate(zip(S, cfg["lines"])):
        toks = txt.split()
        ws = HX.words_dp(m, toks)
        if ws is None:
            bad.append((r, txt)); continue
        for w, ((a, b), t) in enumerate(zip(ws, toks)):
            k = f"h{pg}r{r}w{w}"; words[k] = m[:, max(0, a - 3):b + 3].copy(); labels[k] = t
    if verbose:
        print(f"page {pg}: lines {len(bases)}/{len(cfg['lines'])}, words {len(labels)}, failed lines {bad}")
    pickle.dump((words, labels), open(os.path.join(HW.OUT, f"hr_{pg}.pkl"), "wb"))
    return words, labels
