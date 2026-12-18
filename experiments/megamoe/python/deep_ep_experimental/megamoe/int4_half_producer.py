"""CPU schedule oracle for the independent cooperative K128 producer."""


def weight_tasks(ends, core, *, columns, groups):
    if not 0 <= core < 28 or len(columns) != 2 or len(groups) != 2:
        raise ValueError('Expected two phases and core 0..27')
    fragments = []
    begin = 0
    for expert, end in enumerate(ends):
        if type(end) is not int or end < begin:
            raise ValueError('Expected monotone integer ends')
        fragments.extend((expert, row, min(row + 256, end)) for row in range(begin, end, 256))
        begin = end
    batches = (len(fragments) + 3) // 4
    order = []
    for batch in range(batches):
        order.append((0, batch))
        if batch:
            order.append((1, batch - 1))
    if batches:
        order.append((1, batches - 1))
    offsets = [0, 0]
    sequence = 0
    for phase, batch in order:
        items = fragments[batch * 4:batch * 4 + 4]
        n, k = columns[phase], groups[phase]
        first = (core + 28 - offsets[phase] % 28) % 28
        for task in range(first, len(items) * n, 28):
            fragment, column = divmod(task, n)
            expert, begin, end = items[fragment]
            for group in range(k):
                yield phase, batch * 4 + fragment, expert, begin, end, column, group, sequence
                sequence += 1
        offsets[phase] += len(items) * n
