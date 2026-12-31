"""The measured components of the method and the baseline that accompanies them.

probability holds the frozen MTransition prior, cost holds the reviewer-aware
inspection-time estimator, scheduler holds the interval selection rule, and
agentic holds the autonomous-investigation baseline. Each is frozen or fitted
once and then read by the runtime and the analysis without further updates."""
