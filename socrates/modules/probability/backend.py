"""Local vision-language model backend for single-token readout and bounded generation.

The backend loads an unmodified base model from disk, requires a
conditional-generation head, and exposes two operations: the logits of a
declared set of single-token answers at one decoding position, and a bounded
greedy continuation. The visual token budget, context capacity and decoding
length are held constant across runs unless explicitly overridden."""

import json
from pathlib import Path

from .config import MODEL_NAME
from .registry import StepCodeRegistry

PROCESSOR_OPTIONS = dict(min_pixels=65536, max_pixels=301056)
CONTEXT_LIMIT = 32768
GENERATION_TOKENS = 320


class ContextCapacityError(ValueError):
    """The rendered evidence does not fit the model's context capacity."""


class FrozenQwen:
    """A frozen local vision-language model read out through next-token logits.

    MTransition asks for the probability of one action code and of Yes/No at a
    single decoding position, so the model must expose a conditional-generation
    head. The visual token budget, context capacity and decoding length are
    protocol parameters held constant across models so a comparison varies the
    weights alone.
    """

    def __init__(self, model_path, device="auto", *, code_registry_path=None,
                 model_name=MODEL_NAME, processor_options=None, context_limit=CONTEXT_LIMIT):
        path = Path(model_path)
        if not path.is_dir() or (path / 'adapter_config.json').exists():
            raise ValueError('Provide a local unmodified base model directory, not a LoRA adapter')
        registry_path = Path(code_registry_path) if code_registry_path else path / 'step_code_registry.json'
        if not registry_path.is_file():
            raise ValueError('Provide an external action-code registry via --code-registry')
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        architecture = (config.get('architectures') or [None])[0]
        if not isinstance(architecture, str) or not architecture.endswith('ForConditionalGeneration'):
            raise ValueError('Model must declare a conditional-generation architecture for single-token readout')
        options = dict(PROCESSOR_OPTIONS if processor_options is None else processor_options)
        self.identity = dict(model=model_name, architecture=architecture,
                             model_type=config.get('model_type'),
                             processor_options=options,
                             context_limit=context_limit, generation_tokens=GENERATION_TOKENS,
                             decoding='greedy')
        self.context_limit = context_limit
        import torch
        import transformers
        from transformers import AutoProcessor
        model_class = getattr(transformers, architecture, None)
        if model_class is None:
            raise ValueError(f'The installed transformers does not provide {architecture}')
        self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True, **options)
        self.registry = StepCodeRegistry.load(registry_path, self.processor.tokenizer)
        self.identity['code_registry_sha256'] = self.registry.sha256
        self.model = model_class.from_pretrained(
            str(path), local_files_only=True, torch_dtype="auto", device_map=device,
            attn_implementation="sdpa", use_safetensors=True)
        self.model.eval()
        self.model.requires_grad_(False)
        self.torch = torch

    def codes(self, identity, count):
        return self.registry.episode_codes(identity, count)

    def _inputs(self, content, prompt, reserve=0):
        messages = [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [item["image"] for item in content if item["type"] == "image"]
        inputs = self.processor(text=[text], images=images or None, padding=True, return_tensors="pt")
        if inputs["input_ids"].shape[-1] + reserve > self.context_limit:
            raise ContextCapacityError("Complete trajectory exceeds context capacity; evidence is not truncated")
        return inputs.to(self.model.device)

    def scores(self, content, prompt, answers):
        ids = [self.processor.tokenizer.encode(a, add_special_tokens=False) for a in answers]
        if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(ids):
            raise ValueError("Answers must be distinct single tokens")
        inputs = self._inputs(content, prompt)
        with self.torch.inference_mode():
            logits = self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1).logits[0, -1].float()
        return logits[[x[0] for x in ids]].cpu().tolist()

    def generate(self, content, prompt):
        inputs = self._inputs(content, prompt, reserve=GENERATION_TOKENS)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=GENERATION_TOKENS,
                                         use_cache=True, logits_to_keep=1)
        return self.processor.batch_decode(output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
