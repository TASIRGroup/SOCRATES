"""Model identity: registry determinism and reload, tokenizer and identity matching, the base-model requirement, and declared variant options carried into the run record."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from socrates.modules.probability import FrozenQwen, StepCodeRegistry


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        if len(text) == 2 and text.isascii() and text.isupper():
            return [1000 + (ord(text[0]) - 65) * 26 + ord(text[1]) - 65]
        return [1, 2]


def test_registry_matches_source_determinism_and_can_be_reloaded(tmp_path):
    registry = StepCodeRegistry.from_tokenizer(Tokenizer())
    assert len(registry.texts) == 256
    assert registry.texts[:3] == ('AA', 'AB', 'AC')
    codes = registry.episode_codes('attempt-2', 5)
    assert codes == tuple(sorted(registry.texts,
        key=lambda code: hashlib.sha256(f'17:attempt-2:{code}'.encode()).digest())[:5])
    file = tmp_path / 'registry.json'
    registry.save(file)
    loaded = StepCodeRegistry.load(file, Tokenizer())
    assert loaded == registry and loaded.sha256 == registry.sha256
    value = json.loads(file.read_text())
    value.pop('sha256')
    file.write_text(json.dumps(value))
    assert StepCodeRegistry.load(file, Tokenizer()) == registry


@pytest.mark.parametrize('fault', ['id', 'duplicate', 'hash', 'multitoken'])
def test_registry_rejects_mismatched_tokenizer_or_identity(tmp_path, fault):
    registry = StepCodeRegistry.from_tokenizer(Tokenizer(), count=3)
    value = dict(texts=list(registry.texts), token_ids=list(registry.token_ids), sha256=registry.sha256)
    if fault == 'id': value['token_ids'][0] += 1
    elif fault == 'duplicate': value['texts'][1] = value['texts'][0]
    elif fault == 'hash': value['sha256'] = '0' * 64
    else: value['texts'][0] = 'multiple tokens'
    file = tmp_path / 'registry.json'
    file.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        StepCodeRegistry.load(file, Tokenizer())


def test_missing_registry_errors_before_loading_gpu_model(tmp_path):
    with pytest.raises(ValueError, match='action-code registry'):
        FrozenQwen(tmp_path)


def test_adapter_is_not_accepted_as_the_base_model(tmp_path):
    (tmp_path / 'adapter_config.json').write_text('{}')
    with pytest.raises(ValueError, match='not a LoRA adapter'):
        FrozenQwen(tmp_path)


def test_backend_freezes_model_and_records_architecture(tmp_path, monkeypatch):
    registry = tmp_path / 'registry.json'
    StepCodeRegistry.from_tokenizer(Tokenizer(), count=3).save(registry)
    (tmp_path / 'config.json').write_text(json.dumps(
        dict(architectures=['Qwen3VLForConditionalGeneration'], model_type='qwen3_vl')))
    calls = []
    model = SimpleNamespace(eval=lambda: calls.append('eval'),
                            requires_grad_=lambda enabled: calls.append(('requires_grad', enabled)))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace(tokenizer=Tokenizer())),
        Qwen3VLForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *args, **kwargs: model)))
    backend = FrozenQwen(tmp_path, code_registry_path=registry)
    assert calls == ['eval', ('requires_grad', False)]
    assert backend.identity['architecture'] == 'Qwen3VLForConditionalGeneration'
    assert backend.registry.sha256 == StepCodeRegistry.from_tokenizer(Tokenizer(), count=3).sha256


def test_model_identity_follows_the_declared_variant(tmp_path, monkeypatch):
    registry = tmp_path / 'registry.json'
    StepCodeRegistry.from_tokenizer(Tokenizer(), count=3).save(registry)
    (tmp_path / 'config.json').write_text(json.dumps(
        dict(architectures=['InternVLForConditionalGeneration'], model_type='internvl')))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace(tokenizer=Tokenizer())),
        InternVLForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace(
            eval=lambda: None, requires_grad_=lambda enabled: None))))
    backend = FrozenQwen(tmp_path, code_registry_path=registry,
                         model_name='OpenGVLab/InternVL3-38B-hf', processor_options={})
    assert backend.identity['model'] == 'OpenGVLab/InternVL3-38B-hf'
    assert backend.identity['processor_options'] == {}
    assert backend.identity['context_limit'] == 32768 and backend.identity['decoding'] == 'greedy'


def test_model_without_a_generation_head_is_not_a_logit_backend(tmp_path):
    registry = tmp_path / 'registry.json'
    StepCodeRegistry.from_tokenizer(Tokenizer(), count=3).save(registry)
    (tmp_path / 'config.json').write_text(json.dumps(dict(architectures=['Qwen3VLModel'])))
    with pytest.raises(ValueError, match='conditional-generation architecture'):
        FrozenQwen(tmp_path, code_registry_path=registry)
