"""The frozen single-token action-code registry.

Each action is named by a code that the model's tokenizer encodes as exactly
one token, so a readout is a softmax over a fixed vocabulary. The registry is
built once from the tokenizer, digested, and reloaded against the same tokenizer
at run time; the digest travels with every reported prior run."""

import hashlib
import json
import string
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StepCodeRegistry:
    texts: tuple[str, ...]
    token_ids: tuple[int, ...]

    @classmethod
    def from_tokenizer(cls, tokenizer, count=256):
        texts, ids = [], []
        if not 1 <= count <= 256:
            raise ValueError('Code registry count must be between one and 256')
        for a in string.ascii_uppercase:
            for b in string.ascii_uppercase:
                code = a+b
                encoded = tokenizer.encode(code, add_special_tokens=False)
                if len(encoded) == 1 and encoded[0] not in ids:
                    texts.append(code)
                    ids.append(int(encoded[0]))
                if len(texts) == count:
                    return cls(tuple(texts), tuple(ids))
        raise ValueError('Tokenizer does not expose enough distinct single-token action codes')

    @property
    def sha256(self):
        payload = json.dumps(dict(texts=self.texts, token_ids=self.token_ids), ensure_ascii=False,
                             sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(payload).hexdigest()

    def validate(self, tokenizer):
        if (not self.texts or len(self.texts) > 256 or len(self.texts) != len(self.token_ids)
                or len(set(self.texts)) != len(self.texts) or len(set(self.token_ids)) != len(self.token_ids)):
            raise ValueError('Frozen action-code registry must contain distinct codes and token IDs')
        for text, token in zip(self.texts, self.token_ids):
            if not isinstance(text, str) or type(token) is not int or tokenizer.encode(text, add_special_tokens=False) != [token]:
                raise ValueError('Action-code registry does not match the model tokenizer')

    @classmethod
    def load(cls, path, tokenizer):
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        registry = cls(tuple(value['texts']), tuple(value['token_ids']))
        registry.validate(tokenizer)
        if value.get('sha256', registry.sha256) != registry.sha256:
            raise ValueError('Frozen action-code registry digest mismatch')
        return registry

    def save(self, path):
        Path(path).write_text(json.dumps(dict(texts=self.texts, token_ids=self.token_ids, sha256=self.sha256),
                                         indent=2), encoding='utf-8')

    def episode_codes(self, episode_id, step_count, seed=17):
        if not episode_id or not 1 <= step_count <= len(self.texts):
            raise ValueError('Provide an episode identity and a step count within the frozen registry')
        return tuple(sorted(self.texts,
            key=lambda code: hashlib.sha256(f'{seed}:{episode_id}:{code}'.encode()).digest())[:step_count])
