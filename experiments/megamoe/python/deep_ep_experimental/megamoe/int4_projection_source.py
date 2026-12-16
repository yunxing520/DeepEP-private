"""Generate isolated epilogue schedules without changing the baseline header."""


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unknown projection anchor: ' + old[:80])
    return text.replace(old, new)


def projection_variant(text, mode):
    if mode not in ('baseline', 'contiguous', 'cache'):
        raise ValueError('Projection mode must be baseline, contiguous or cache')
    if mode == 'baseline':
        return text
    marker = '__global__ __aicore__ void LiquidProjection('
    if text.count(marker) != 1:
        raise ValueError('Unknown projection signature')
    start = text.index(marker)
    end = text.index('\n}  // namespace row_quant', start)
    body = text[start:end]
    body = _replace(body,
        '    const int first = GetBlockIdx();\n    const int stride = GetBlockNum();\n',
        '    const int rowsPerCore = (rows + GetBlockNum() - 1) / GetBlockNum();\n'
        '    const int first = GetBlockIdx() * rowsPerCore;\n'
        '    const int limit = first + rowsPerCore < rows ? first + rowsPerCore : rows;\n'
        '    const int stride = 1;\n')
    body = _replace(body, 'row < rows; row += stride', 'row < limit; row += stride')
    body = _replace(body, 'if (row + stride < rows) {', 'if (row + stride < limit) {')
    if body.count('        inputs.FreeTensor(data);\n') != 1:
        raise ValueError('Unknown projection input lifetime')
    if mode == 'contiguous':
        return text[:start] + body + text[end:]
    body = _replace(body, '    pipe.InitBuffer(inputs, 2, inputWidth * 8);',
        '    pipe.InitBuffer(inputs, 2, inputWidth * 4);\n'
        '    TBuf<TPosition::VECCALC> channelScratch;\n'
        '    pipe.InitBuffer(channelScratch, 2 * inputWidth * 4);\n'
        '    auto channelValues = channelScratch.Get<float>();')
    body = _replace(body,
        '    LoadProjection(inputs, gDot, gChannels, first, expertIds[first], inputWidth);',
        '    int activeBank = 0;\n'
        '    int activeExpert = expertIds[first];\n'
        '    LoadCachedProjection(inputs, gDot, gChannels, channelValues, first, activeExpert, inputWidth, true);')
    body = _replace(body,
        '        if (row + stride < limit) {\n'
        '            LoadProjection(inputs, gDot, gChannels, row + stride, expertIds[row + stride], inputWidth);\n'
        '        }',
        '        int nextBank = activeBank;\n'
        '        int nextExpert = activeExpert;\n'
        '        if (row + stride < limit) {\n'
        '            nextExpert = expertIds[row + stride];\n'
        '            nextBank = activeBank ^ (nextExpert != activeExpert);\n'
        '            LoadCachedProjection(inputs, gDot, gChannels, channelValues[nextBank * inputWidth],\n'
        '                                 row + stride, nextExpert, inputWidth, nextExpert != activeExpert);\n'
        '        }')
    body = _replace(body,
        'reinterpret_cast<__ubuf__ float*>(dots + inputWidth)',
        'reinterpret_cast<__ubuf__ float*>(channelValues[activeBank * inputWidth].GetPhyAddr())')
    body = _replace(body, '        outputs.FreeTensor(ready);\n',
        '        outputs.FreeTensor(ready);\n'
        '        activeBank = nextBank;\n'
        '        activeExpert = nextExpert;\n')
    helper = '''// The next dot allocation waits for its reused slot's V_MTE2 event.
// That row is at least as recent as the last read of the inactive channel bank.
// EnQue covers both dot and optional channel DMA before vector consumption.
__aicore__ inline void LoadCachedProjection(TQue<QuePosition::VECIN, 2>& inputs,
    const GlobalTensor<int32_t>& gDot, const GlobalTensor<float>& gChannels,
    LocalTensor<float> channelBank, int row, int expert, int inputWidth, bool loadChannels)
{
    auto data = inputs.AllocTensor<int32_t>();
    DataCopy(data, gDot[row * inputWidth], inputWidth);
    if (loadChannels) DataCopy(channelBank, gChannels[expert * inputWidth], inputWidth);
    inputs.EnQue(data);
}

'''
    insert = text.rfind('template <int stage>', 0, start)
    return text[:insert] + helper + text[insert:start] + body + text[end:]
