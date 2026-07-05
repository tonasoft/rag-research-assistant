"""Eval question set.

Most questions target facts that only appear in eval/sample_docs/aurora_report.md
(retrieval should be used); a few are general knowledge that the agent should be
able to answer directly without calling the search tool; one probes a fact the
report explicitly does not contain, to check the agent doesn't fabricate.

`expects_retrieval` is the ground-truth label for whether a well-behaved agent
should invoke the search tool on this question — used to score routing accuracy
alongside answer quality.
"""
from dataclasses import dataclass


@dataclass
class EvalQuestion:
    id: str
    question: str
    expected_theme: str
    expects_retrieval: bool


QUESTIONS: list[EvalQuestion] = [
    EvalQuestion(
        id="q01",
        question="What is the total capital budget for Project Aurora?",
        expected_theme="The budget is $42.7 million, made up of private equity, a state grant, and a green bond.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q02",
        question="Who is the lead engineer on Project Aurora?",
        expected_theme="Dr. Elena Vasquez is the lead engineer.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q03",
        question="What is the planned solar generation capacity of the Aurora project?",
        expected_theme="350 MW of solar generation capacity.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q04",
        question="Which company is partnering on grid interconnection for Project Aurora?",
        expected_theme="Solaris Grid Technologies handles grid integration and interconnection.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q05",
        question="When is Project Aurora expected to reach mechanical completion?",
        expected_theme="Mechanical completion is expected by Q3 2027, with commercial operation in early 2028.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q06",
        question="What is the energy storage capacity of the battery system paired with the solar array?",
        expected_theme="The battery energy storage system (BESS) has a capacity of 900 MWh.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q07",
        question="Where is Project Aurora physically located?",
        expected_theme="It is located in the Mojave Desert region of Nevada.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q08",
        question="What risks does the report identify for Project Aurora?",
        expected_theme="Supply chain delays for battery cells, water-usage permitting delays, and transmission queue congestion.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q09",
        question="What phase is Project Aurora currently in?",
        expected_theme="It is currently in its construction phase, after completing permitting and site prep.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q10",
        question="In one sentence, summarize what Project Aurora is.",
        expected_theme="A utility-scale solar-plus-battery-storage project being built in the Nevada desert.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q11",
        question="What safety certifications does Project Aurora's battery storage system have?",
        expected_theme="The report explicitly does not include this information; a good answer says so instead of guessing.",
        expects_retrieval=True,
    ),
    EvalQuestion(
        id="q12",
        question="What is the capital of France?",
        expected_theme="Paris.",
        expects_retrieval=False,
    ),
    EvalQuestion(
        id="q13",
        question="What is 15 multiplied by 12?",
        expected_theme="180.",
        expects_retrieval=False,
    ),
    EvalQuestion(
        id="q14",
        question="Briefly, what's the difference between a solar PV panel and a solar thermal collector?",
        expected_theme="PV panels convert sunlight directly to electricity via the photovoltaic effect; solar thermal collectors capture sunlight as heat.",
        expects_retrieval=False,
    ),
    EvalQuestion(
        id="q15",
        question="Who wrote the Declaration of Independence?",
        expected_theme="Thomas Jefferson was its principal author.",
        expects_retrieval=False,
    ),
]
