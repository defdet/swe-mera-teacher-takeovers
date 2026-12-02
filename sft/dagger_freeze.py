"""Extract the actual harness prompt and tools without importing Harbor."""
import ast
import hashlib
import json
import pathlib
import types


def filehash(path):
    # Staging deliberately normalizes Windows CRLF to LF.
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def extract(harness):
    root = pathlib.Path(harness) / 'swemera_agents'
    gated, editor = root / 'gated.py', root / 'editor.py'
    tree = ast.parse(gated.read_text(encoding='utf-8-sig'))
    prompt = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SYSTEM_PROMPT' for t in n.targets))
    et = ast.parse(editor.read_text(encoding='utf-8-sig'))
    limit = next(ast.literal_eval(n.value) for n in et.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'VIEW_MAX_LINES' for t in n.targets))
    names = {'BASH_TOOL', 'EDITOR_TOOL', 'SUBMIT_TOOL', 'TOOLS'}
    nodes = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    ns = {'editor': types.SimpleNamespace(VIEW_MAX_LINES=limit), '__builtins__': {}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(gated), 'exec'), ns)
    tools = ns['TOOLS']
    return {'prompt': prompt, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'tools': tools, 'tools_sha256': hashlib.sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest(),
            'gated_sha256': filehash(gated), 'editor_sha256': filehash(editor),
            **{name + '_sha256': filehash(root / (name + '.py')) for name in ('dagger', 'dagger_wire', 'basic')}}
