"""Prime verifiers.v1 plugin. Workers receive only the pinned training split."""

import json
from pathlib import Path

import verifiers.v1 as vf

from viveka.rl_tasks import digest, score

__all__ = ["ContinualTaskset"]


class Data(vf.TaskData):
    domain: str
    answer: str


class Task(vf.Task[Data]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.)
    async def correct(self, trace: vf.Trace) -> float:
        return score(self.data.domain, self.data.answer, trace.last_reply or "")


class Config(vf.TasksetConfig):
    manifest: Path
    checksum: str


class ContinualTaskset(vf.Taskset[Task, Config]):
    def load(self):
        payload = json.loads(self.config.manifest.read_text())
        if digest(payload) != self.config.checksum or payload["split"] != "train":
            raise ValueError("training manifest mismatch")
        for row in payload["rows"]:
            yield Task(Data(id=row["id"], prompt=row["prompt"], domain=payload["domain"],
                            answer=row["answer"]), self.config.task)
