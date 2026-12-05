"""Select fixed-size Qwen4 memory support from training-only lookup traces."""
from collections import Counter


def select(traces, budget, retained=0):
    """Return historical and technical supports plus coverage on identical traces.

    Each trace contains address tuples at each prediction position, the first
    supervised position, and relative indexes for reviewed technical targets.
    """
    counts = Counter()
    technical = Counter()
    header = set()
    for positions, first, marked in traces:
        if not 0 < first < len(positions) or any(
            index < 0 or first + index >= len(positions) for index in marked
        ):
            raise ValueError('Address and supervision boundaries disagree')
        header.update(row for position in positions[:8] for row in position)
        for index, position in enumerate(positions):
            counts.update(position)
            if index >= first:
                counts.update(position)
        for index in marked:
            technical.update(positions[first + index])
    eligible = counts.keys() - header
    if not 0 < budget <= len(eligible) or not technical.keys() & eligible:
        raise ValueError('Insufficient eligible historical or technical addresses')
    historical = sorted(eligible, key=lambda row: (-counts[row], row))[:budget]
    if not 0 <= retained < budget:
        raise ValueError('Retained historical prefix must leave room for targeted rows')
    anchors = historical[:retained]
    targeted = anchors + sorted(
        eligible - set(anchors), key=lambda row: (-technical[row], -counts[row], row)
    )[:budget - retained]

    def coverage(support):
        chosen = set(support)
        result = {}
        for name in ('all', 'supervised', 'technical'):
            positions = (
                addresses
                for sequence, first, marked in traces
                for index, addresses in enumerate(sequence)
                if name == 'all' or (index >= first and
                   (name == 'supervised' or index - first in marked))
            )
            total = reached = occurrences = selected = 0
            for addresses in positions:
                hits = sum(address in chosen for address in addresses)
                total += 1
                reached += hits > 0
                occurrences += len(addresses)
                selected += hits
            result[name] = dict(positions=total, reached=reached,
                                lookups=occurrences, selected_lookups=selected)
        return result

    return dict(
        historical=historical, targeted=targeted,
        overlap=len(set(historical) & set(targeted)), eligible_rows=len(eligible),
        historical_coverage=coverage(historical), targeted_coverage=coverage(targeted),
    )
