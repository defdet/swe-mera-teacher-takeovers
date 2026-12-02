"""Score tool syntax with the shipping parser; never dispatch a parsed call."""
import argparse
import json
import sys

import jsonschema
from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers import ToolParserManager


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_dir")
    args = cli.parse_args()
    data=json.load(sys.stdin)
    request=ChatCompletionRequest(model="policy",messages=[{"role":"user","content":"tool validation"}],
                                  tools=data["tools"],tool_choice="auto")
    schemas={t["function"]["name"]:t["function"]["parameters"] for t in data["tools"]}
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    parser=ToolParserManager.get_tool_parser("qwen3_coder")
    output=[]
    for row in data["rows"]:
        text=row["text"].split("</think>")[-1].removesuffix("<|im_end|>")
        parsed=parser(tokenizer,request.tools).extract_tool_calls(text,request)
        valid=True
        names=[]
        for tc in parsed.tool_calls:
            name=tc.function.name
            names.append(name)
            try:
                jsonschema.validate(json.loads(tc.function.arguments),schemas[name])
            except (jsonschema.ValidationError,KeyError,ValueError):
                valid=False
        output.append(dict(task=row["task"],calls=names,valid=bool(names) and valid,
                           finish=row["finish"],generated=row["usage"]["completion_tokens"]))
    print("TOOL_RESULT "+json.dumps(output))


if __name__=="__main__":
    main()
