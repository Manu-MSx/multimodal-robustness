"""Offline frozen backbones and ordered clean/corruption cache for the bounded fixture."""
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image
import torch
import torchvision
from transformers import BertModel, BertTokenizerFast

from guards import atomic, check, check_binding, digest, sha
from robust_mm.data.image_corruptions import corrupt_image
from robust_mm.data.text_corruptions import corrupt_text


def read_fixture():
    from guards import check_row
    data = Path("data")
    meta = json.loads((data / "dataset.json").read_text())
    for name in ("rows", "conditions"):
        check(sha(data / (name + ".jsonl")) == meta[name + "_sha256"], "staged data digest mismatch")
    rows, ids = {}, defaultdict(list)
    for line in (data / "rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        check_row(row)
        key = row["sample_id"]
        check(key not in rows and isinstance(key, str), "duplicate fixture member")
        relative = Path(row["image_path"])
        check(not relative.is_absolute() and ".." not in relative.parts, "image outside data")
        check(sha(data / relative) == row["image_sha256"], "image digest mismatch")
        check(isinstance(row["text"], str), "text type mismatch")
        rows[key] = row
        ids[row["role"]].append(key)
    for role, n in {"head_fit": 257, "temp_fit": 129, "gate_fit": 129, "validation": 257}.items():
        check(len(ids[role]) == n, "role count differs from frozen selection")
    check(dict(meta["role_counts"]) == {r:len(v) for r,v in ids.items()} and
          meta["role_order_sha256"] == {r:digest(v) for r,v in ids.items()} and
          meta["heldout_ids_in_payload"] == 0 and meta["production_authorized"] is False and
          meta["label_order_sha256"] == "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c",
          "stage membership/order/class reference mismatch")
    conds = {}
    for line in (data / "conditions.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        sid = c["sample_id"]
        key = sid, c["condition"]
        check(key not in conds and sid in rows and c["base_split"] == rows[sid]["split"],
              "condition membership mismatch")
        check(rows[sid]["role"] in {"validation", "head_fit"}, "condition not bound to permitted role")
        check(set(c["availability"]) == {"image", "text"} and
              all(type(v) is bool for v in c["availability"].values()) and any(c["availability"].values()),
              "invalid condition mask")
        donor = c["source_sample_id_if_swapped"]
        if c["condition"] in {"wrong_image", "wrong_text"}:
            check(donor in rows and donor != sid and rows[donor]["split"] == "validation" and
                  rows[donor]["target"] != rows[sid]["target"], "invalid semantic-conflict donor")
        else:
            check(donor is None, "unexpected donor")
        conds[key] = c
    anchors = ids["validation"][:65]
    names = ["clean", "missing_image", "missing_text"]
    for family in ("gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation"):
        names.extend(family + "_" + level for level in ("mild", "medium", "severe"))
    names += ["wrong_image", "wrong_text", "combined_medium"]
    train_names = [n for n in names if n in {"clean", "missing_image", "missing_text"}
                   or n.startswith(("gaussian_noise_", "token_deletion_"))]
    expected = {(sid, n) for sid in anchors for n in names} | {
        (sid, n) for sid in ids["head_fit"] for n in train_names}
    check(set(conds) == expected, "corruption roster differs from frozen selection")
    return meta, rows, ids, conds, names


def load_models():
    weights = torchvision.models.ResNeXt50_32X4D_Weights.IMAGENET1K_V2
    visual = torchvision.models.resnext50_32x4d(weights=None)
    visual.load_state_dict(torch.load("models/resnext.pth", weights_only=True, map_location="cpu"), strict=True)
    check(visual.fc.in_features == 2048, "image backbone readout dimension")
    visual.fc = torch.nn.Identity()
    transform = weights.transforms()
    tokenizer = BertTokenizerFast.from_pretrained("models/bert", local_files_only=True)
    bert, info = BertModel.from_pretrained("models/bert", local_files_only=True, use_safetensors=True,
                                           add_pooling_layer=False, output_loading_info=True)
    check(not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"],
          "BERT backbone incomplete or mismatched")
    check(not [k for k in info["unexpected_keys"] if not k.startswith(("cls.", "pooler.", "bert.pooler."))
               and not k.endswith("position_ids")], "unexpected BERT tensors")
    check(bert.config.hidden_size == 768 and bert.config.num_hidden_layers == 12 and
          tokenizer.vocab_size == 30522 and tokenizer.cls_token_id == 101 and tokenizer.sep_token_id == 102
          and tokenizer.do_lower_case and bert.pooler is None, "BERT readout/tokenizer contract")
    check(transform.crop_size == [224] and transform.resize_size == [232] and transform.antialias,
          "preprocessing contract")
    for model in (visual, bert):
        model.cuda().eval().requires_grad_(False)
        check(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()),
              "encoder freeze failure")
    return visual, bert, transform, tokenizer


class EncoderCache:
    def __init__(self, rows, models, evidence):
        self.rows = rows
        self.visual, self.bert, self.transform, self.tokenizer = models
        self.evidence = evidence
        self.cache = {}
        self.checked = set()

    def block(self, modality, requests, label, repeat_check=True):
        # Requests are tuples (raw source ID, family, severity, exact per-example seed).
        ev, n = self.evidence, len(requests)
        if modality == "image":
            def prepare():
                batch = []
                for sid, family, level, seed in requests:
                    with Image.open(Path("data") / self.rows[sid]["image_path"]) as im:
                        rgb = im.convert("RGB")
                    if family != "clean":
                        rgb = corrupt_image(rgb, family, level, seed)
                    batch.append(self.transform(rgb))
                return torch.stack(batch)
            x = ev.measure("image_decode_perturb_preprocess", prepare, n, path=label)
            forward = lambda: self.visual(x.cuda()).cpu()
            extra = {}
        else:
            def tokenize():
                texts = [corrupt_text(self.rows[sid]["text"], family, level, seed)
                         if family != "clean" else self.rows[sid]["text"] for sid, family, level, seed in requests]
                return self.tokenizer(texts, padding="longest", truncation=True, max_length=512, return_tensors="pt")
            x = ev.measure("text_perturb_tokenize", tokenize, n, path=label)
            lengths = x["attention_mask"].sum(1)
            check((x["input_ids"][:, 0] == 101).all() and
                  (x["input_ids"].gather(1, (lengths - 1).view(-1, 1)) == 102).all() and
                  int(lengths.min()) >= 2 and int(lengths.max()) <= 512, "tokenizer lengths or special tokens")
            extra = {"min_tokens": int(lengths.min()), "max_tokens": int(lengths.max()),
                     "padded_tokens": int(x["input_ids"].numel()), "real_tokens": int(lengths.sum())}
            def forward():
                output = self.bert(**{k: v.cuda() for k, v in x.items()})
                return output.last_hidden_state[:, 0, :].contiguous().cpu()
        with torch.no_grad():
            result = ev.measure(modality + "_encode_transfer", forward, n, path=label, **extra)
            check(result.dtype == torch.float32 and result.shape == (n, 2048 if modality == "image" else 768)
                  and torch.isfinite(result).all(), "nonfinite/wrong-shape feature")
            if repeat_check and modality not in self.checked:
                rerun = ev.measure(modality + "_repeat_fixed_batch", forward, n, path=label, **extra)
                torch.testing.assert_close(result, rerun, atol=1e-6, rtol=1e-5)
                ev.details[modality + "_repeat_max_abs"] = (result - rerun).abs().max().item()
                self.checked.add(modality)
        return result

    def get(self, modality, requests, label):
        todo = list(dict.fromkeys(req for req in requests if (modality, req) not in self.cache))
        step = 32 if modality == "image" else 16
        for j in range(0, len(todo), step):
            block = todo[j:j + step]
            features = self.block(modality, block, label)
            self.cache.update({(modality, req): row for req, row in zip(block, features)})
        return torch.stack([self.cache[(modality, req)] for req in requests])


def clean_req(sid):
    return (sid, "clean", "clean", 0)


def feature_batch(cache, members, conditions, path):
    reqs = {"image": [], "text": []}
    masks = []
    for sid, c in zip(members, conditions, strict=True):
        req = {mod: clean_req(sid) for mod in reqs}
        mask = [True, True]
        if c is not None:
            check(c["sample_id"] == sid, "condition/member order mismatch")
            mask = [c["availability"][m] for m in reqs]
            for piece in c["components"] if c["condition"] == "combined_medium" else (c,):
                mod, family = piece["affected_modality"], piece["corruption_type"]
                if family == "semantic_conflict":
                    req[mod] = clean_req(c["source_sample_id_if_swapped"])
                elif family in {"gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation"}:
                    req[mod] = (sid, family, piece["severity"], piece["random_seed"])
            if c["condition"] == "combined_medium":
                check(req["image"][1:3] == ("gaussian_noise", "medium") and
                      req["text"][1:3] == ("token_deletion", "medium"), "combined binding")
        for mod in reqs:
            reqs[mod].append(req[mod])
        masks.append(mask)
    return (cache.get("image", reqs["image"], path), cache.get("text", reqs["text"], path),
            torch.tensor(masks, dtype=torch.bool), torch.tensor([cache.rows[s]["target"] for s in members]))


def roundtrip(shard, ids, arrays, context, ev):
    bound = dict(context, ordered_id_target=digest(list(zip(ids, arrays[-1].tolist()))))
    ev.measure("feature_shard_write_fsync", lambda: atomic(shard, lambda f: torch.save(
        {"context": bound, "ids": ids, "data": arrays}, f)), len(ids), bytes_raw=sum(t.numel()*t.element_size() for t in arrays))
    obj = ev.measure("feature_shard_read", lambda: torch.load(shard, weights_only=True), len(ids), bytes=shard.stat().st_size)
    check_binding(obj["context"], bound)
    check(obj["ids"] == ids and all(torch.equal(a, b) for a, b in zip(arrays, obj["data"], strict=True)),
          "ordered feature/target shard changed")
    return obj["data"]
