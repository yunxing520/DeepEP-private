"""CPU contract for the device-side two-batch fragment schedule.

The kernel walks device prefixes on every replay. This model is for independent
coverage validation; it never copies routing metadata to the host at runtime.
"""


def fragments(ends):
    result, begin = [], 0
    for expert,end in enumerate(ends):
        if type(end) is not int or end < begin:
            raise ValueError('Expected monotone integer expert ends')
        result.extend((expert,row,min(row+256,end)) for row in range(begin,end,256))
        begin = end
    return result


def task_order(batches):
    result = []
    for batch in range(batches):
        result.append((1,batch))
        if batch:
            result.append((2,batch-1))
    if batches:
        result.append((2,batches-1))
    return result


def column_tasks(count,columns,offset):
    result = [[] for _ in range(28)]
    for fragment in range(count):
        for column in range(columns):
            result[(offset+fragment*columns+column)%28].append((fragment,column))
    return result


def tile_flag(fragment,phase,column):
    return (fragment*32+(phase-1)*16+column)*32


def activation_flag(capacity,fragment,worker):
    return (capacity*32+fragment*28+worker)*32


def activation_workers(rows):
    return list(range(min(rows,28)))


def reset_flags(memory):
    for address in memory:
        memory[address] = 0
