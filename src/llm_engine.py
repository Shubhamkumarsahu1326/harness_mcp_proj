import json
import os
import re
import uuid
import torch
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import MAX_NEW_TOKENS, MAX_TOOL_OUTPUT_CHARS


class LocalDory4BChat:
    def __init__(self, model_path: str):
        assert os.path.isdir(model_path), f"Dory-4B model folder not found at: {model_path}"
        print(f"Loading offline Dory-4B from {model_path}...")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map={"": 0},
            max_memory={0: "5400MiB", "cpu": "3000MiB"},
            low_cpu_mem_usage=True,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.model.eval()

    def generate_reply(self, messages: list[BaseMessage]) -> str:
        chat = []
        for m in messages:
            if isinstance(m, SystemMessage):
                chat.append({"role": "system", "content": m.content})
            elif isinstance(m, HumanMessage):
                chat.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                if m.tool_calls:
                    content = json.dumps(
                        {"tool": m.tool_calls[0]["name"], "args": m.tool_calls[0]["args"]}
                    )
                else:
                    content = m.content
                chat.append({"role": "assistant", "content": content})
            elif isinstance(m, ToolMessage):
                tool_out = str(m.content)
                if len(tool_out) > MAX_TOOL_OUTPUT_CHARS:
                    tool_out = (
                        tool_out[:MAX_TOOL_OUTPUT_CHARS]
                        + "\n...[TRUNCATED: Read specific headings/paragraphs instead of full 40-page file]..."
                    )
                chat.append({"role": "user", "content": f"Tool output ({m.name}):\n{tool_out}"})

        prompt_text = self.tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Close Dory's open <think> tag if the chat template emitted one, or inject empty block
        if prompt_text.endswith("<think>\n") or prompt_text.endswith("<think>"):
            prompt_text += "</think>\n"
        elif not prompt_text.endswith("<think>\n</think>\n"):
            prompt_text += "<think>\n</think>\n"

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to("cuda")

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        raw = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        print(f"\n[Dory Raw Output]:\n{raw}\n{'-'*40}")
        cleaned = raw.split("</think>")[-1].strip()
        return cleaned


def format_tools_for_prompt(tools: list) -> str:
    lines = []
    for t in tools:
        schema = t.args_schema if isinstance(t.args_schema, dict) else {}
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        arg_parts = []
        for k, v in props.items():
            req_tag = "*" if k in required else "?"
            arg_parts.append(f"{k}{req_tag}: {v.get('type', 'any')}")
        desc = (t.description or "").splitlines()[0][:140]
        lines.append(f"- {t.name}({', '.join(arg_parts)}): {desc}")
    return "\n".join(lines)


def parse_tool_call(text: str, valid_tool_names: set[str]) -> AIMessage:
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not candidates:
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            candidates.append(brace_match.group(1))

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
            tool_name = payload.get("tool") or payload.get("name")
            tool_args = payload.get("args") or payload.get("arguments") or {}
            if tool_name in valid_tool_names and isinstance(tool_args, dict):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": tool_name,
                            "args": tool_args,
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call",
                        }
                    ],
                )
        except json.JSONDecodeError:
            continue

    return AIMessage(content=text)
