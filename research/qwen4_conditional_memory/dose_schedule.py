"""Plan common cumulative supervised doses at whole-example boundaries."""
from dataclasses import dataclass
from itertools import cycle
from random import Random


@dataclass(frozen=True)
class ScheduledExample:
    index: int
    identifier: str
    exposure: int
    milestone: int | None


def plan(records, milestones, seed):
    """Orders a unique pass before repeating the same shuffled curriculum.

    The caller provides encoded (ID, token sequence, supervised boundary) tuples.
    A single update may cross multiple nominal milestones. Reject schedules that
    cannot assign each checkpoint a distinct whole-example boundary.
    """
    targets = tuple(milestones)
    if not targets or sorted(set(targets)) != list(targets) or targets[0] < 1:
        raise ValueError('Milestones must be positive and strictly increasing')
    if not records or len({row[0] for row in records}) != len(records):
        raise ValueError('Expected nonempty curriculum with unique identifiers')
    token_counts = [len(tokens) - start for _, tokens, start in records]
    if any(not 0 < start < len(tokens) for _, tokens, start in records):
        raise ValueError('Each example requires context and supervised tokens')

    indices = list(range(len(records)))
    Random(seed).shuffle(indices)
    exposure = 0
    milestone_index = 0
    for index in cycle(indices):
        exposure += token_counts[index]
        milestone = None
        if exposure >= targets[milestone_index]:
            milestone = targets[milestone_index]
            milestone_index += 1
            if milestone_index < len(targets) and exposure >= targets[milestone_index]:
                raise ValueError('Milestones are closer than a whole training example')
        yield ScheduledExample(index, records[index][0], exposure, milestone)
        if milestone_index == len(targets):
            break
