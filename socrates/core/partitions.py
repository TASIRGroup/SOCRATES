"""Task-content grouping for the training and evaluation partitions.

Two recorded episodes can carry the same task content, so the partition unit is
the content group rather than the episode. Duplicate-content identities are
resolved transitively into one group, and a group reaching two partitions is
rejected. Cross-validation folds and the cost-training boundary are formed from
these groups."""

def validate_duplicate_partitions(records):
    groups = {}
    for duplicate, partition in records:
        if duplicate is None:
            continue
        if not isinstance(duplicate, str) or not duplicate.strip():
            raise ValueError('Duplicate-content groups require nonempty string identities')
        if duplicate in groups and groups[duplicate] != partition:
            raise ValueError('Duplicate-content identity leaks across partitions')
        groups[duplicate] = partition


def task_content_groups(task_ids, duplicates):
    parents = {task: task for task in task_ids}

    def root(task):
        while parents[task] != task:
            parents[task] = parents[parents[task]]
            task = parents[task]
        return task

    seen = {}
    for task, duplicate in zip(task_ids, duplicates):
        if duplicate is not None:
            if not isinstance(duplicate, str) or not duplicate.strip():
                raise ValueError('Duplicate-content groups require nonempty string identities')
            if duplicate in seen:
                a, b = root(task), root(seen[duplicate])
                parents[max(a, b)] = min(a, b)
            seen[duplicate] = task
    return [root(task) for task in task_ids]
