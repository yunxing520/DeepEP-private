"""Four input banks for the opt-in ordered SIMD4 return Combine."""


def _replace(text, before, after, count=1):
    if text.count(before) != count:
        raise ValueError('Combine prefetch anchor changed: '+before[:80])
    return text.replace(before, after)


def prefetch_variant(text, depth=2):
    if type(depth) is not int or depth not in (2,4):
        raise ValueError('Combine prefetch requires two or four input banks')
    if depth == 2:
        return text
    marker='__aicore__ inline void LoadContributions('
    if text.count(marker) != 1 or text.count('__simd_callee__ inline void CombineFour(') != 1:
        raise ValueError('Four-row Combine requires the SIMD4 source')
    start=text.index(marker)
    prefix,body=text[:start],text[start:]
    body=_replace(body,'TQue<QuePosition::VECIN, 2>','TQue<QuePosition::VECIN, 4>',2)
    body=_replace(body,'pipe.InitBuffer(inputs, 2, 8 * width);','pipe.InitBuffer(inputs, 4, 8 * width);')
    body=_replace(body,'    TokenScales meta[2]{};\n','    TokenScales meta[4]{};\n')
    before='''    LoadContributions(src, first, inputs, meta[0]);
    for (int token = first; token < tokens; token += stride, bank ^= 1) {
        if (token + stride < tokens) LoadContributions(src, token + stride, inputs, meta[bank ^ 1]);
        auto codes = inputs.DeQue<int8_t>();
'''
    after='''    for (int lookahead = 0; lookahead < 4 && first + lookahead * stride < tokens; ++lookahead)
        LoadContributions(src, first + lookahead * stride, inputs, meta[lookahead]);
    for (int token = first; token < tokens; token += stride, bank = (bank + 1) % 4) {
        auto codes = inputs.DeQue<int8_t>();
'''
    body=_replace(body,before,after)
    body=_replace(body,'        outputs.FreeTensor(ready);\n',
        '''        outputs.FreeTensor(ready);
        if (token + 4 * stride < tokens)
            LoadContributions(src, token + 4 * stride, inputs, meta[bank]);
''')
    body=_replace(body,'LiquidCombine<<<liquid256::blocks, 20 * width, stream>>>',
                       'LiquidCombine<<<liquid256::blocks, 36 * width, stream>>>')
    return prefix+body
