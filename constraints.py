"""Constraints Filter - Business logic for licensing, geo, and parental controls."""
import time

class ConstraintsFilter:
    def __init__(self, items_df):
        self.items = items_df.set_index("item_id").to_dict("index")
        self._pinned = {iid for iid, row in self.items.items() if row.get("editorial_pin")}

    def filter(self, candidate_iids, user, now_ts=None):
        now = now_ts or int(time.time())
        kept, reasons = [], {}
        for iid in candidate_iids:
            it = self.items.get(iid)
            if not it: reasons["missing"] = reasons.get("missing", 0) + 1; continue
            if it["blackout"]: reasons["blackout"] = reasons.get("blackout", 0) + 1; continue
            if user["region"] not in it["region_avail"]: reasons["region"] = reasons.get("region", 0) + 1; continue
            if it["maturity"] > user["parental_max"]: reasons["maturity"] = reasons.get("maturity", 0) + 1; continue
            if not (it["license_start"] <= now <= it["license_end"]): reasons["license"] = reasons.get("license", 0) + 1; continue
            kept.append(iid)
        return kept, reasons

    def editorial_pins(self, candidate_iids, top_n=3):
        return [iid for iid in candidate_iids if iid in self._pinned][:top_n]
