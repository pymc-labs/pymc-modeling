from . import computing, core, marketing, tracking

TASKS = {**computing.TASKS, **core.TASKS, **marketing.TASKS, **tracking.TASKS}
PILOT = ("prior-elicitation", "causalpy-inference")
