from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalIntentGraspLLM:
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        precision: str = "auto",
        max_input_tokens: int = 4096,
        max_new_tokens: int = 2048,
        thinking: str = "default",
    ) -> None:
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = torch.device(device)
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking

        if precision == "auto":
            if device == "cuda":
                dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
            elif device == "mps":
                dtype = torch.float16
            else:
                dtype = torch.float32
        else:
            dtype = {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }[precision]

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
        ).to(self.device)

        self.model.eval()

        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.tokenizer.eos_token_id

        self.is_qwen = (
            "qwen" in str(self.model.config.model_type).lower()
        )

        if thinking != "default" and not self.is_qwen:
            raise ValueError(
                "--thinking enabled/disabled is supported here only "
                "for Qwen models."
            )

        self.settings = {
            "model_name": model_name,
            "device": str(self.device),
            "precision": str(dtype),
            "max_input_tokens": max_input_tokens,
            "max_new_tokens": max_new_tokens,
            "thinking": thinking,
            "do_sample": False,
        }

    def render_prompt(
        self,
        user_prompt: str,
        assistant_prefix: str,
    ) -> str:
        template_kwargs: dict[str, Any] = {}

        if self.thinking != "default":
            template_kwargs["enable_thinking"] = (
                self.thinking == "enabled"
            )

        # For Qwen thinking mode, place the assistant prompting prefix
        # after the opening thinking marker when the template provides it.
        if self.is_qwen:
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )

            if assistant_prefix:
                stripped = rendered.rstrip()

                if stripped.endswith("<think>"):
                    rendered += assistant_prefix + "\n"
                elif (
                    self.thinking == "enabled"
                    or self.thinking == "default"
                ):
                    # Some templates open the thinking block only when
                    # generation begins.
                    rendered += "<think>\n" + assistant_prefix + "\n"
                else:
                    rendered += assistant_prefix + "\n"

            return rendered

        if assistant_prefix:
            return self.tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant_prefix},
                ],
                tokenize=False,
                continue_final_message=True,
            )

        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def generate(
        self,
        user_prompt: str,
        assistant_prefix: str = "",
    ) -> dict[str, Any]:
        rendered = self.render_prompt(user_prompt, assistant_prefix)

        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
        )

        input_tokens = encoded["input_ids"].shape[1]

        if input_tokens > self.max_input_tokens:
            raise ValueError(
                f"Input has {input_tokens} tokens, exceeding "
                f"--max-input-tokens={self.max_input_tokens}. "
                "Increase the limit rather than silently truncating."
            )

        model_limit = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if (
            model_limit is not None
            and input_tokens + self.max_new_tokens > model_limit
        ):
            raise ValueError(
                "Input plus generation budget exceeds the model's "
                f"context capacity ({model_limit})."
            )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        self.synchronize()
        start = time.perf_counter()

        output = self.model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.pad_token_id,
            use_cache=True,
        )

        self.synchronize()
        elapsed = time.perf_counter() - start

        new_ids = output[0, input_tokens:]

        text = self.tokenizer.decode(
            new_ids,
            skip_special_tokens=True,
        )

        return {
            "generated_text": text,
            "input_tokens": int(input_tokens),
            "output_tokens": int(len(new_ids)),
            "generation_seconds": elapsed,
            "reached_generation_limit": (
                len(new_ids) >= self.max_new_tokens
            ),
        }