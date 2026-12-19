"""field-by-field verdicts for the console.

deliberately imports score.py rather than reimplementing: digits()/name_key()/f1()/money_flagged()
are the project's definition of correct, and a second copy here would eventually disagree with it.
"""
import json

import score


def gt_lookup(gt_path, rid):
    if not gt_path:
        return {}
    for line in open(gt_path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("id") == rid:
            return r.get("gt_parse") or {}
    return {}


def _one(x):
    if isinstance(x, list):
        return x[0] if x and isinstance(x[0], dict) else {}
    return x if isinstance(x, dict) else {}


def side(rec, g):
    """one run's entry scored against normalized ground truth."""
    e = (rec or {}).get("entry") or {}
    raw_items = [i for i in score.as_list(e.get("items")) if isinstance(i, dict)]
    keys = [(score.name_key(i.get("name")), score.digits(i.get("price"))) for i in raw_items]
    fields = {}
    for k, gold in (("total", g["total"]), ("subtotal", g["subtotal"]), ("tax", g["tax"])):
        got = score.digits(e.get(k))
        fields[k] = {"shown": e.get(k) or "", "gold": gold,
                     "ok": (got == gold) if gold else None}
    itemf = score.f1(keys, g["items"])
    pricef = score.f1([p for _, p in keys], [p for _, p in g["items"]])
    return {"entry": e, "fields": fields,
            "items": [{"name": i.get("name") or "", "qty": i.get("qty") or "", "price": i.get("price") or ""}
                      for i in raw_items],
            "item_f1": round(itemf, 3), "price_f1": round(pricef, 3),
            "exact": bool(g["total"]) and bool(fields["total"]["ok"]) and itemf == 1.0,
            "flagged": score.money_flagged(e),
            "review": e.get("review") or [],
            "seconds": (rec or {}).get("seconds"),
            "turns": len((rec or {}).get("trace") or []),
            "reads": sum(1 for t in (rec or {}).get("tools") or [] if t.get("tool") == "read_region"),
            "trace": (rec or {}).get("trace") or [],
            "error": (rec or {}).get("error")}


def build(gt_path, rid, rec_a, rec_b=None):
    gt_raw = gt_lookup(gt_path, rid)
    g = score.gt_fields(gt_raw)
    sub, tot = _one(gt_raw.get("sub_total")), _one(gt_raw.get("total"))
    out = {"id": rid, "gt": g,
           "gt_display": {"total": tot.get("total_price") or "", "subtotal": sub.get("subtotal_price") or "",
                          "tax": sub.get("tax_price") or "", "discount": sub.get("discount_price") or "",
                          "items": [{"name": m.get("nm") or "", "qty": m.get("cnt") or "", "price": m.get("price") or ""}
                                    for m in score.as_list(gt_raw.get("menu")) if isinstance(m, dict)]}}
    if rec_a is not None:
        out["a"] = side(rec_a, g)
    if rec_b is not None:
        out["b"] = side(rec_b, g)
    return out
