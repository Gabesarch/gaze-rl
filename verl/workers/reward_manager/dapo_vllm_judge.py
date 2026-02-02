# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


_LLM_JUDGE_REWARD_TYPES = {"llm_judge", "instruction_following_llm_judge"}
_LOGGER = logging.getLogger(__name__)


@register("dapo_vllm_judge")
class DAPOVLLMJudgeRewardManager(AbstractRewardManager):
    """DAPO reward manager with optional vLLM online judge via OpenAI API."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        max_resp_len=None,
        overlong_buffer_cfg=None,
        llm_judge_kwargs: dict | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len

        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, (
                f"max_resp_len must be provided if {overlong_buffer_cfg=}, but got None"
            )
            assert self.max_resp_len >= self.overlong_buffer_cfg.len, (
                "max_resp_len must be larger than overlong_buffer.len"
            )

        self.llm_judge_kwargs = llm_judge_kwargs or {}
        self._client = None
        self._async_client = None
        self._sampling_params: dict[str, Any] | None = None

        self._judge_model_name = self.llm_judge_kwargs.get("model_name", "qwen_vllm")
        self._judge_api_key = self.llm_judge_kwargs.get("api_key") or os.environ.get("VLLM_API_KEY", "qwen")
        self._judge_base_url = (
            self.llm_judge_kwargs.get("base_url")
            or os.environ.get("VLLM_JUDGE_BASE_URL")
        )
        if self._judge_base_url is None:
            port = (
                self.llm_judge_kwargs.get("port")
                or os.environ.get("VLLM_JUDGE_PORT")
                or os.environ.get("VLLM_PORT")
                or "8000"
            )
            self._judge_base_url = f"http://localhost:{port}/v1"
        self._judge_server_root = self._judge_base_url
        if self._judge_server_root.endswith("/v1"):
            self._judge_server_root = self._judge_server_root[:-3]
        self._judge_timeout = float(self.llm_judge_kwargs.get("timeout", 60))

        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        self._judge_prompt_path = self.llm_judge_kwargs.get(
            "prompt_path",
            os.path.join(repo_root, "examples", "prompts", "llm_judge_reference.txt"),
        )
        self._judge_prompt_template = self.llm_judge_kwargs.get("prompt_template")
        if self._judge_prompt_template is None:
            if not os.path.exists(self._judge_prompt_path):
                raise FileNotFoundError(f"LLM judge prompt not found: {self._judge_prompt_path}")
            with open(self._judge_prompt_path, "r", encoding="utf-8") as handle:
                self._judge_prompt_template = handle.read()

        self._judge_score_scale = self.llm_judge_kwargs.get("score_scale", "minus1_to_1")
        self._judge_sleep_level = int(self.llm_judge_kwargs.get("sleep_level", 1))
        self._judge_enable_sleep = self.llm_judge_kwargs.get("enable_sleep_mode", True)
        self._judge_wake_tags = self.llm_judge_kwargs.get("wake_tags", ["kv_cache", "weights"])
        self._judge_log_outputs = self.llm_judge_kwargs.get("log_outputs", True)
        self._debug_enabled = bool(self.llm_judge_kwargs.get("debug_enabled", True))
        self._debug_output_dir = self.llm_judge_kwargs.get(
            "debug_output_dir",
            os.path.join(repo_root, "outputs", "llm_judge_debug"),
        )
        self._debug_max_items = int(self.llm_judge_kwargs.get("debug_max_items", 16))
        self._debug_saved = 0
        self._debug_every = int(self.llm_judge_kwargs.get("debug_every", 1))
        self._debug_file_path = None
        if self._debug_enabled:
            os.makedirs(self._debug_output_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self._debug_file_path = os.path.join(
                self._debug_output_dir, f"llm_judge_debug_{timestamp}_{os.getpid()}.jsonl"
            )
            _LOGGER.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))
            _LOGGER.info("LLM judge debug enabled, writing to %s", self._debug_file_path)
            print(f"[llm_judge] debug enabled, writing to {self._debug_file_path}")

    def _debug(self, message: str) -> None:
        if not self._debug_enabled:
            return
        _LOGGER.info("%s", message)
        print(f"[llm_judge] {message}")

    def _ensure_client(self) -> None:
        if self._client is not None and self._async_client is not None:
            return
        try:
            from openai import AsyncOpenAI, OpenAI
        except Exception:
            try:
                from openai import OpenAI
            except Exception as exc:
                raise RuntimeError("openai python client is required for LLM judge reward.") from exc
            AsyncOpenAI = None

        if not self._judge_base_url:
            raise ValueError("llm_judge_kwargs.base_url or VLLM_JUDGE_BASE_URL must be set for online judge.")
        _LOGGER.info("Initializing vLLM judge client base_url=%s model=%s", self._judge_base_url, self._judge_model_name)
        self._debug(f"init client base_url={self._judge_base_url} model={self._judge_model_name}")

        if self._client is None:
            self._client = OpenAI(
                api_key=self._judge_api_key, base_url=self._judge_base_url, timeout=self._judge_timeout
            )
        if self._async_client is None and AsyncOpenAI is not None:
            self._async_client = AsyncOpenAI(
                api_key=self._judge_api_key, base_url=self._judge_base_url, timeout=self._judge_timeout
            )
        self._sampling_params = {
            "temperature": self.llm_judge_kwargs.get("temperature", 0.0),
            "top_p": self.llm_judge_kwargs.get("top_p", 1.0),
            "max_tokens": self.llm_judge_kwargs.get("max_tokens", 2048),
            "presence_penalty": self.llm_judge_kwargs.get("presence_penalty", 0.0),
            "frequency_penalty": self.llm_judge_kwargs.get("frequency_penalty", 0.0),
        }
        self._extra_body = {}
        if self.llm_judge_kwargs.get("top_k") is not None:
            self._extra_body["top_k"] = self.llm_judge_kwargs.get("top_k")
        if self.llm_judge_kwargs.get("min_p") is not None:
            self._extra_body["min_p"] = self.llm_judge_kwargs.get("min_p")
        stop = self.llm_judge_kwargs.get("stop")
        if stop:
            self._sampling_params["stop"] = stop
        _LOGGER.info("Initialized vLLM judge sampling params=%s", self._sampling_params)
        self._debug(f"sampling params {self._sampling_params}")
        if self._extra_body:
            _LOGGER.info("Initialized vLLM judge extra_body=%s", self._extra_body)
            self._debug(f"extra_body {self._extra_body}")

    def _post_sleep_wake(self, action: str, level: int | None = None, tags: list[str] | None = None) -> None:
        if not self._judge_server_root:
            return
        if action not in {"sleep", "wake_up"}:
            return
        params = {}
        if level is not None:
            params["level"] = str(level)
        if tags:
            params["tags"] = ",".join(tags)
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"{self._judge_server_root}/{action}{query}"
        try:
            req = urllib.request.Request(url, method="POST")
            with urllib.request.urlopen(req, timeout=self._judge_timeout) as resp:
                _LOGGER.info("vLLM server %s -> %s", action, resp.status)
        except Exception as exc:
            _LOGGER.warning("vLLM server %s failed: %s", action, exc)

    def _is_sleeping(self) -> bool | None:
        if not self._judge_server_root:
            return None
        url = f"{self._judge_server_root}/is_sleeping"
        try:
            with urllib.request.urlopen(url, timeout=self._judge_timeout) as resp:
                data = resp.read().decode("utf-8")
            payload = json.loads(data)
            if isinstance(payload, dict):
                value = payload.get("sleeping")
                if isinstance(value, bool):
                    return value
            if isinstance(payload, bool):
                return payload
        except Exception as exc:
            _LOGGER.warning("vLLM server is_sleeping failed: %s", exc)
        return None

    def _wait_sleep_state(self, expect_sleeping: bool, timeout: float = 30.0) -> None:
        if not self._judge_server_root:
            return
        start = time.time()
        last = None
        while True:
            last = self._is_sleeping()
            if last is None:
                break
            if last == expect_sleeping:
                break
            if time.time() - start > timeout:
                _LOGGER.warning(
                    "Timed out waiting for vLLM sleep state=%s (last=%s)",
                    expect_sleeping,
                    last,
                )
                break
            time.sleep(0.2)

    def _wake_llm(self) -> None:
        if not self._judge_enable_sleep:
            return
        self._post_sleep_wake("wake_up")
        self._wait_sleep_state(expect_sleeping=False)
        self._debug("wake_up")

    def _sleep_llm(self) -> None:
        if not self._judge_enable_sleep:
            return
        _LOGGER.info("vLLM judge sleep(level=%s)", self._judge_sleep_level)
        self._post_sleep_wake("sleep", level=self._judge_sleep_level)
        self._wait_sleep_state(expect_sleeping=True)
        self._debug(f"sleep level={self._judge_sleep_level}")

    def _format_messages(self, messages: list[dict[str, Any]]) -> str:
        parts = []
        for msg in messages:
            role = str(msg.get("role", "")).strip() or "unknown"
            content = msg.get("content", "")
            parts.append(f"{role.capitalize()}: {content}")
        return "\n".join(parts)

    def _get_conversation_text(self, data_item, fallback_prompt: str) -> str:
        prompt_data = data_item.non_tensor_batch.get("prompt")
        if isinstance(prompt_data, dict) and "messages" in prompt_data:
            prompt_data = prompt_data["messages"]
        if isinstance(prompt_data, (list, tuple)) and prompt_data and isinstance(prompt_data[0], dict):
            filtered = [msg for msg in prompt_data if str(msg.get("role", "")).strip().lower() != "system"]
            return self._format_messages(filtered)
        return fallback_prompt

    def _build_judge_prompt(self, conversation: str, output: str, label: str) -> str:
        prompt = self._judge_prompt_template
        prompt = prompt.replace("{input}", str(conversation))
        prompt = prompt.replace("{output}", str(output))
        prompt = prompt.replace("{label}", str(label))
        self._debug(f"built judge prompt len={len(prompt)}")
        return prompt

    def _extract_score(self, text: str) -> float | None:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            payload = match.group(0)
            try:
                data = json.loads(payload)
                score = data.get("SCORE") if isinstance(data, dict) else None
                if score is None and isinstance(data, dict):
                    score = data.get("score")
                if score is not None:
                    return float(score)
            except Exception:
                pass

        match = re.search(r"\"?SCORE\"?\s*:\s*\"?([0-9]+(?:\.[0-9]+)?)\"?", text, re.IGNORECASE)
        if match:
            return float(match.group(1))

        match = re.search(r"\b(10|[1-9])(?:\.\d+)?\b", text)
        if match:
            return float(match.group(1))

        return None

    def _scale_score(self, raw_score: float | None) -> float:
        if raw_score is None:
            return 0.0
        raw_score = max(1.0, min(10.0, float(raw_score)))
        scale = str(self._judge_score_scale).lower()
        if scale in {"raw", "none"}:
            return raw_score
        if scale in {"0-1", "0_to_1", "zero_to_one"}:
            return (raw_score - 1.0) / 9.0
        if scale in {"-1-1", "-1_to_1", "minus1_to_1"}:
            return (raw_score - 5.5) / 4.5
        return (raw_score - 1.0) / 9.0

    async def _judge_one(self, prompt: str, semaphore: asyncio.Semaphore) -> tuple[float, float, str]:
        async with semaphore:
            if self._async_client is not None:
                response = await self._async_client.chat.completions.create(
                    model=self._judge_model_name,
                    messages=[{"role": "user", "content": prompt}],
                    extra_body=self._extra_body if self._extra_body else None,
                    **self._sampling_params,
                )
            else:
                response = await asyncio.to_thread(
                    self._client.chat.completions.create,
                    model=self._judge_model_name,
                    messages=[{"role": "user", "content": prompt}],
                    extra_body=self._extra_body if self._extra_body else None,
                    **self._sampling_params,
                )
        text = response.choices[0].message.content or ""
        raw_score = self._extract_score(text)
        scaled_score = self._scale_score(raw_score)
        self._debug(f"parsed score raw={raw_score} scaled={scaled_score}")
        return scaled_score, (raw_score if raw_score is not None else 0.0), text

    async def _judge_batch_async(self, prompts: list[str]) -> tuple[list[float], list[float], list[str]]:
        self._ensure_client()
        _LOGGER.info("LLM judge generating for %d prompts via OpenAI API", len(prompts))
        self._debug(f"generate start batch={len(prompts)}")
        self._wake_llm()

        max_concurrent = int(self.llm_judge_kwargs.get("max_concurrent_requests", 8))
        if max_concurrent <= 0:
            max_concurrent = 1
        semaphore = asyncio.Semaphore(max_concurrent)

        try:
            results = await asyncio.gather(*(self._judge_one(prompt, semaphore) for prompt in prompts))
        finally:
            self._sleep_llm()
        _LOGGER.info("LLM judge generation complete")
        self._debug("generate done")
        scaled_scores, raw_scores, texts = zip(*results) if results else ([], [], [])
        return list(scaled_scores), list(raw_scores), list(texts)

    def _judge_batch(self, prompts: list[str]) -> tuple[list[float], list[float], list[str]]:
        # Use thread-compatible async loop management instead of asyncio.run()
        start = time.perf_counter()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self._judge_batch_async(prompts))
        finally:
            elapsed = time.perf_counter() - start
            avg = (elapsed / len(prompts)) if prompts else 0.0
            _LOGGER.info(
                "LLM judge batch complete total_s=%.3f avg_s=%.3f prompts=%d",
                elapsed,
                avg,
                len(prompts),
            )
            self._debug(f"judge batch total_s={elapsed:.3f} avg_s={avg:.3f} prompts={len(prompts)}")
            loop.close()

    def _maybe_save_debug(self, payload: dict[str, Any]) -> None:
        if not self._debug_enabled or self._debug_file_path is None:
            return
        if self._debug_saved >= self._debug_max_items:
            return
        if (self._debug_saved % self._debug_every) != 0:
            self._debug_saved += 1
            return
        payload = dict(payload)
        payload["ts"] = time.time()
        payload["pid"] = os.getpid()
        with open(self._debug_file_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._debug_saved += 1

    def __call__(self, data: DataProto, return_dict: bool = False):
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_print_data_sources = {}

        llm_indices = []
        llm_prompts = []
        llm_meta = []

        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            eos_token = self.tokenizer.eos_token
            if response_str.endswith(eos_token):
                response_str = response_str[: -len(eos_token)]

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
            extra_info["rollout_reward_scores"] = rollout_reward_scores

            reward_type = None
            if isinstance(extra_info, dict):
                reward_type = extra_info.get("reward_type")
                if isinstance(reward_type, str):
                    reward_type = reward_type.strip().lower()

            if reward_type in _LLM_JUDGE_REWARD_TYPES:
                _LOGGER.info("Routing to LLM judge reward_type=%s data_source=%s", reward_type, data_source)
                self._debug(f"route to llm_judge reward_type={reward_type} data_source={data_source}")
                conversation = self._get_conversation_text(data_item, prompt_str)
                judge_prompt = self._build_judge_prompt(
                    conversation=conversation,
                    output=response_str,
                    label=ground_truth,
                )
                self._maybe_save_debug(
                    {
                        "stage": "judge_prompt",
                        "uid": data_item.non_tensor_batch.get("uid"),
                        "data_source": data_source,
                        "reward_type": reward_type,
                        "prompt": judge_prompt,
                        "conversation": conversation,
                        "response": response_str,
                        "ground_truth": ground_truth,
                    }
                )
                llm_indices.append(i)
                llm_prompts.append(judge_prompt)
                llm_meta.append(
                    {
                        "prompt_str": prompt_str,
                        "response_str": response_str,
                        "ground_truth": ground_truth,
                        "data_source": data_source,
                        "valid_response_length": int(valid_response_length),
                    }
                )
                continue

            _LOGGER.debug("Using default compute_score for data_source=%s", data_source)
            result = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if isinstance(result, dict):
                score = result["score"]
                for key, value in result.items():
                    reward_extra_info[key].append(value)
            else:
                score = result
                reward_extra_info["acc"].append(score)

            reward = score
            if self.overlong_buffer_cfg and self.overlong_buffer_cfg.enable:
                overlong_buffer_len = self.overlong_buffer_cfg.len
                expected_len = self.max_resp_len - overlong_buffer_len
                exceed_len = valid_response_length - expected_len
                overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
                overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
                reward += overlong_reward
                self._debug(
                    f"overlong_penalty applied len={valid_response_length} exceed={exceed_len} "
                    f"penalty={overlong_reward}"
                )
                if self.overlong_buffer_cfg.log:
                    reward_extra_info["overlong_reward"].append(overlong_reward)
                    reward_extra_info["overlong"].append(overlong_reward < 0)

            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(result, dict):
                    for key, value in result.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if llm_prompts:
            _LOGGER.info("Scoring %d items with LLM judge", len(llm_prompts))
            scaled_scores, raw_scores, outputs = self._judge_batch(llm_prompts)
            for idx, scaled_score, raw_score, output_text, meta in zip(
                llm_indices, scaled_scores, raw_scores, outputs, llm_meta
            ):
                reward = scaled_score
                if self.overlong_buffer_cfg and self.overlong_buffer_cfg.enable:
                    overlong_buffer_len = self.overlong_buffer_cfg.len
                    expected_len = self.max_resp_len - overlong_buffer_len
                    exceed_len = meta["valid_response_length"] - expected_len
                    overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
                    overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
                    reward += overlong_reward
                    self._debug(
                        f"overlong_penalty(llm) len={meta['valid_response_length']} exceed={exceed_len} "
                        f"penalty={overlong_reward}"
                    )
                    if self.overlong_buffer_cfg.log:
                        reward_extra_info["overlong_reward"].append(overlong_reward)
                        reward_extra_info["overlong"].append(overlong_reward < 0)

                reward_tensor[idx, meta["valid_response_length"] - 1] = reward
                reward_extra_info["llm_judge_score"].append(raw_score)
                reward_extra_info["llm_judge_reward"].append(scaled_score)
                self._maybe_save_debug(
                    {
                        "stage": "judge_output",
                        "data_source": meta["data_source"],
                        "raw_score": raw_score,
                        "scaled_score": scaled_score,
                        "judge_output": output_text,
                        "prompt": meta["prompt_str"],
                        "response": meta["response_str"],
                        "ground_truth": meta["ground_truth"],
                    }
                )
                if self._judge_log_outputs:
                    reward_extra_info["llm_judge_output"].append(output_text)

                data_source = meta["data_source"]
                if data_source not in already_print_data_sources:
                    already_print_data_sources[data_source] = 0
                if already_print_data_sources[data_source] < self.num_examine:
                    already_print_data_sources[data_source] += 1
                    print("[prompt]", meta["prompt_str"])
                    print("[response]", meta["response_str"])
                    print("[ground_truth]", meta["ground_truth"])
                    print("[llm_judge_score]", raw_score)
                    print("[llm_judge_reward]", scaled_score)
                    if self._judge_log_outputs:
                        print("[llm_judge_output]", output_text)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        return reward_tensor
