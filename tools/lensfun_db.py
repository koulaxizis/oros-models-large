#!/usr/bin/env python3
"""Write lensfun/lensfun.json from a Lensfun database folder (data/db).

orOS Photo Lab's Lens correction (LENS-1) reads this file: the cameras
(maker, model, mount, crop factor), the mounts' compatibilities, and every
lens with its calibrations (distortion, TCA, vignetting), in one compact,
deterministic JSON. The numbers are copied as written; nothing is fitted
or changed, only fewer of them are kept:

  - a lens's maker and model are the untranslated ones (no lang attribute);
  - vignetting rows that differ only in the distance keep the farthest one
    (the usual case: the rows of a lens at 10 m and 1000 m are the same);
  - lenses without any calibration are left out.

The Lensfun database is (c) the Lensfun contributors, under CC BY-SA 3.0;
this file is an adaptation of it and is shared under the same licence
(lensfun/LICENSE).

    python3 tools/lensfun_db.py <lensfun checkout>/data/db lensfun/lensfun.json --commit <sha>

Standard library only. Run it with python3 -I.
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

NUM = {"focal", "aperture", "distance", "a", "b", "c", "k1", "k2", "k3", "kr", "kb",
       "vr", "cr", "br", "vb", "cb", "bb", "real-focal"}


def text(el, name):
    """The untranslated child text (no lang attribute), else the first."""
    best = None
    for c in el.findall(name):
        if c.get("lang") is None:
            return (c.text or "").strip()
        if best is None:
            best = (c.text or "").strip()
    return best or ""


def num(v):
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError("not a number")
    return int(f) if f == int(f) and abs(f) < 1e9 else round(f, 7)


def attrs(el, names):
    out = []
    for n in names:
        v = el.get(n)
        out.append(num(v) if v is not None else 0)
    return out


def lens_entry(lens):
    cal = lens.find("calibration")
    if cal is None:
        return None
    e = {"m": text(lens, "maker"), "n": text(lens, "model"),
         "mt": sorted({(m.text or "").strip() for m in lens.findall("mount") if (m.text or "").strip()})}
    crop = lens.findtext("cropfactor")
    e["c"] = num(crop) if crop else 1
    ar = lens.findtext("aspect-ratio")
    if ar:
        ar = ar.strip()
        e["a"] = num(float(ar.split(":")[0]) / float(ar.split(":")[1])) if ":" in ar else num(ar)
    t = (lens.findtext("type") or "rectilinear").strip()
    if t != "rectilinear":
        e["t"] = t
    d, tc, vg = [], [], {}
    for x in cal:
        if not isinstance(x.tag, str):
            continue
        m = x.get("model")
        if x.tag == "distortion" and x.get("focal"):
            if m == "ptlens":
                row = [num(x.get("focal")), "p"] + attrs(x, ["a", "b", "c"])
            elif m == "poly3":
                row = [num(x.get("focal")), "3", attrs(x, ["k1"])[0]]
            elif m == "poly5":
                row = [num(x.get("focal")), "5"] + attrs(x, ["k1", "k2"])
            else:
                continue
            if x.get("real-focal"):
                row.append(num(x.get("real-focal")))
            d.append(row)
        elif x.tag == "tca" and x.get("focal"):
            if m == "linear":
                tc.append([num(x.get("focal")), "l"] + attrs(x, ["kr", "kb"]))
            elif m == "poly3":
                vr, cr, br, vb, cb, bb = (x.get(k) for k in ("vr", "cr", "br", "vb", "cb", "bb"))
                tc.append([num(x.get("focal")), "3", num(vr) if vr else 1, num(cr) if cr else 0, num(br) if br else 0,
                           num(vb) if vb else 1, num(cb) if cb else 0, num(bb) if bb else 0])
        elif x.tag == "vignetting" and m == "pa" and x.get("focal") and x.get("aperture"):
            key = (num(x.get("focal")), num(x.get("aperture")))
            dist = num(x.get("distance") or 1000)
            row = [key[0], key[1]] + attrs(x, ["k1", "k2", "k3"])
            if key not in vg or dist >= vg[key][0]:
                vg[key] = (dist, row)
    if not d and not tc and not vg:
        return None
    if d:
        e["d"] = sorted(d, key=lambda r: r[0])
    if tc:
        e["tc"] = sorted(tc, key=lambda r: r[0])
    if vg:
        e["v"] = [vg[k][1] for k in sorted(vg)]
    return e


def build(folder, commit):
    cams, lenses, mounts = [], [], {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".xml"):
            continue
        root = ET.parse(os.path.join(folder, name)).getroot()
        for mt in root.findall("mount"):
            n = text(mt, "name")
            compat = sorted({(c.text or "").strip() for c in mt.findall("compat") if (c.text or "").strip()})
            if n and compat:
                mounts[n] = sorted(set(mounts.get(n, [])) | set(compat))
        for cam in root.findall("camera"):
            crop = cam.findtext("cropfactor")
            mk, md, mt = text(cam, "maker"), text(cam, "model"), (cam.findtext("mount") or "").strip()
            if mk and md and crop:
                cams.append([mk, md, mt, num(crop)])
        for lens in root.findall("lens"):
            e = lens_entry(lens)
            if e and e["n"]:
                lenses.append(e)
    cams.sort(key=lambda r: (r[0].lower(), r[1].lower(), r[2]))
    lenses.sort(key=lambda e: (e["m"].lower(), e["n"].lower(), ",".join(e["mt"]), e["c"]))
    return {"v": 1, "source": "Lensfun database, github.com/lensfun/lensfun data/db at " + commit,
            "licence": "CC BY-SA 3.0, (c) the Lensfun contributors; adapted by tools/lensfun_db.py",
            "mounts": mounts, "cams": cams, "lenses": lenses}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("out")
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    data = build(a.db, a.commit)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    print("%d cameras, %d lenses" % (len(data["cams"]), len(data["lenses"])), file=sys.stderr)


if __name__ == "__main__":
    main()
