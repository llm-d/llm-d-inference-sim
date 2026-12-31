#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The llm-d-inference-sim Authors.
"""Export the pinned SGLang request field schemas without loading the engine.

Only data declarations are evaluated. Methods (including Python validators) do
not contribute JSON Schema constraints; their checks live in the Go validator.
"""

import argparse
import ast
import builtins
from dataclasses import field
from enum import Enum
import json
from pathlib import Path
import subprocess
import typing
import uuid

import pydantic
import pydantic.dataclasses
import typing_extensions

SGLANG_COMMIT = "332d662a9aa2017e408b9dbddf528ef040a3fe74"
SOURCE_FILES = (
    "python/sglang/srt/entrypoints/openai/protocol.py",
    "python/sglang/srt/entrypoints/anthropic/protocol.py",
)


def export(source: Path) -> dict:
    namespace = {
        "__name__": "sglang_request_schema",
        "Enum": Enum,
        "field": field,
        "uuid": uuid,
        "StructuralTag": typing.Any,
        "DEFAULT_FORCE_REASONING_EFFORT": False,
        "msgspec": type("msgspec", (), {"Struct": type("Struct", (), {"__init_subclass__": classmethod(lambda cls, **kw: None)})}),
    }
    for module in (typing, typing_extensions, pydantic):
        namespace.update({key: getattr(module, key) for key in dir(module) if not key.startswith("_")})
    namespace["dataclass"] = pydantic.dataclasses.dataclass

    nodes = {}
    for filename in SOURCE_FILES:
        for node in ast.parse((source / filename).read_text()).body:
            if isinstance(node, ast.ImportFrom) and node.module and (node.module.startswith("openai.") or node.module == "enum"):
                try:
                    exec(compile(ast.Module([node], []), filename, "exec"), namespace)
                except Exception:
                    pass
            if isinstance(node, ast.ClassDef):
                node.body = [item for item in node.body if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))] or [ast.Pass()]
                nodes[node.name] = node
                # A class shadows an import of the same name, e.g. ToolChoice from openai.
                namespace.pop(node.name, None)
            if isinstance(node, ast.FunctionDef):
                nodes[node.name] = node
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                nodes[node.target.id] = node
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        nodes[target.id] = node

    def resolve(name):
        if name in namespace or hasattr(builtins, name):
            return
        node = nodes[name]
        while True:
            try:
                module = ast.fix_missing_locations(ast.Module([node], []))
                exec(compile(module, "sglang_request_schema", "exec"), namespace)
                return
            except NameError as error:
                resolve(error.name)

    for name in list(nodes):
        try:
            resolve(name)
        except Exception:
            pass

    document = {
        "openapi": "3.1.0",
        "info": {"title": "SGLang request schemas", "version": "main"},
        "paths": {},
        "components": {"schemas": {}},
        "x-sglang-commit": SGLANG_COMMIT,
    }
    for path, name in (
        ("/v1/chat/completions", "ChatCompletionRequest"),
        ("/v1/completions", "CompletionRequest"),
        ("/v1/embeddings", "EmbeddingRequest"),
        ("/tokenize", "TokenizeRequest"),
        ("/v1/messages", "AnthropicMessagesRequest"),
        ("/v1/messages/count_tokens", "AnthropicCountTokensRequest"),
        ("/v1/responses", "ResponsesRequest"),
    ):
        obj = namespace[name]
        if hasattr(obj, "model_rebuild"):
            obj.model_rebuild(_types_namespace=namespace)
        schema = pydantic.TypeAdapter(obj).json_schema(ref_template="#/components/schemas/{model}")
        document["components"]["schemas"].update(schema.pop("$defs", {}))
        document["components"]["schemas"][name] = schema
        document["paths"][path] = {"post": {"requestBody": {
            "required": True,
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/" + name}}},
        }}}
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sglang_source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(args.sglang_source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SGLANG_COMMIT:
        parser.error(f"expected SGLang commit {SGLANG_COMMIT}, got {revision}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(export(args.sglang_source), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
