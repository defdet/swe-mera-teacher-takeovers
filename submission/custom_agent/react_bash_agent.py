"""Stage II entry point: swemera-gated v0.3 (bash + str_replace_editor + harness-run submit gate, 1800 s budget).

The evaluator runs custom_agent.react_bash_agent:ReactBashAgent with no agent kwargs, so the
endpoint comes from the environment that its run.sh exports (REACT_AGENT_BASE_URL, OPENAI_BASE_URL);
everything else keeps the agent's defaults. The other modules are copies of harness/swemera_agents/
made by scripts/package-submission.sh (imports of sibling modules made relative).
History: zips up to native-v0.1-r2 shipped swemera-native v0.1 (docs/submissions.md).
"""

import os

from .gated import GatedAgent


class ReactBashAgent(GatedAgent):

    def __init__(self, *args, api_base=None, **kwargs):
        api_base = api_base or os.environ.get("REACT_AGENT_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("no model endpoint: set REACT_AGENT_BASE_URL or OPENAI_BASE_URL")
        super().__init__(*args, api_base=api_base, **kwargs)
