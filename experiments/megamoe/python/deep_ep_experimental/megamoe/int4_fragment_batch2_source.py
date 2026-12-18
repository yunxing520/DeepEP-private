"""Select two fragments while retaining the existing plain-fragment protocol."""


def fragment_batch_variant(source, batch):
    if type(batch) is not int or batch not in (2, 4):
        raise ValueError('Fragment batch requires integer 2 or 4')
    if batch == 4:
        return source
    anchor = 'constexpr uint32_t batchSize = 4;'
    if source.count(anchor) != 1:
        raise ValueError('Fragment batch source anchor changed')
    return source.replace(anchor, 'constexpr uint32_t batchSize = 2;')
