import json

m = "nuimages-v1.0-mini/v1.0-mini/"
sd = json.load(open(m + "sample_data.json"))
oa = json.load(open(m + "object_ann.json"))
key = {s["token"]: s["is_key_frame"] for s in sd}
print("sample_data rows:", len(sd), "| key frames:", sum(key.values()))
print("boxes on key frames:", sum(key.get(a["sample_data_token"]) is True for a in oa))
print("boxes on sweeps:", sum(key.get(a["sample_data_token"]) is False for a in oa))