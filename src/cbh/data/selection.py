# PURPOSE: The SELECTION RECORD of one result as a value: what was read, out of what, and under
#          which rule, identified by the hash of the canonical key list itself. docs/research/
#          code-organisation.md §4 asks for exactly this ("На чём: ID правила отбора, единица
#          наблюдения, ID выборки по хешу канонического списка ключей и сама ссылка на список;
#          число входов, исключений, знаменатель"), and §1 draws the consequence: "Сравнение «на
#          тех же кадрах» требует равенства ключей, а не равенства численности."
#          Before this module the id existed only as an inline expression inside one script, so no
#          second analysis could state its own sample in the same words, and two results could be
#          compared as if they had been measured on the same subset when they had not.
#          selection_id = "sel-" + sha256(canonical JSON of the key list)[:16]; the list itself is
#          canonical because it is rendered by one function here and nowhere else.
# INPUTS: the rule id, the observation unit, the key list of the records actually used, the
#         denominator counts, and how the keys are stored in the artifact.
# OUTPUTS: SelectionRecord, its JSON form (the artifact's on_what block), the id and the full hash.
# KEYWORDS: selection, sample, key_list, selection_id, denominator, provenance
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

SELECTION_SCHEMA = "cbh.selection/1"
KEY_SEPARATOR = "|"


def canonical(obj):
    """The one canonical rendering: sorted keys, no spaces, UTF-8 kept readable. The id of a
    selection is the hash of the key list rendered by THIS function, so two analyses that spell the
    same keys the same way cannot disagree about their sample."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_of(obj):
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def keys_from(records, key_fields=("day", "stamp"), separator=KEY_SEPARATOR):
    """The canonical key of each record, in the order the artifact stores them. This is the adapter
    that reads a stored artifact, old or new, and produces the same key list its producer had."""
    return tuple(separator.join(str(record[name]) for name in key_fields) for record in records)


@dataclass(frozen=True)
class SelectionRecord:
    """One result's sample, as data: the rule, the unit, the keys, how many inputs were read and
    what each count in the denominator is out of."""
    selection_rule_id: str
    observation_unit: str
    keys: tuple                  # the keys of the records actually used, in the analysis's order
    canonical_form: str          # how one key is spelled, e.g. "day|stamp"
    n_inputs: int                # number of input records the analysis read
    denominator: dict            # the counting base, as counts of named sets
    stored_in: str               # where the key list lives in the artifact
    exclusions: dict = field(default_factory=dict)   # excluded records, by named reason
    note: str = ""

    def key_list(self):
        return list(self.keys)

    def key_list_sha256(self):
        """The hash of the canonical key list, not of its count."""
        return sha256_of(self.key_list())

    def selection_id(self):
        return "sel-" + self.key_list_sha256()[:16]

    def as_json(self):
        """The artifact's on_what block: the same words a second analysis uses for its own sample."""
        return {"selection_rule_id": self.selection_rule_id,
                "observation_unit": self.observation_unit,
                "selection_id": self.selection_id(),
                "key_list": {"canonical_form": self.canonical_form, "count": len(self.keys),
                             "sha256": self.key_list_sha256(), "stored_in": self.stored_in},
                "n_inputs": int(self.n_inputs),
                "denominator": dict(self.denominator),
                "exclusions_by_reason": dict(self.exclusions),
                "note": self.note}


def same_sample(left, right):
    """True only when the two records state the same keys in the same order. Two results whose
    counts happen to agree are not on the same sample."""
    return left.keys == right.keys
