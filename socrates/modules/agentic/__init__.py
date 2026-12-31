"""The autonomous-investigation baseline and its declared protocol.

The public surface is the evidence album, the read-only tools, the investigation
loop and the evidence-by-budget grid. The arm answers the same localization
question as the frozen prior while choosing its own evidence accesses."""

from .evidence import EvidenceAlbum
from .investigator import investigate, parse_call
from .protocol import AGENT_PROTOCOL, EVIDENCE_REGIMES, MATCHED_BUDGET, TOOL_BUDGETS, Investigation, grid, matched_budget
from .tools import EvidenceTools