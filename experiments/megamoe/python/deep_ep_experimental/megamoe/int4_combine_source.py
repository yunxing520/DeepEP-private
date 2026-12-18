"""Replace per-slot whole-row UB math with ordered per-column SIMT math."""


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unknown Combine anchor: ' + old[:80])
    return text.replace(old, new)


def combine_helper():
    args = ', '.join('float scale' + str(s) for s in range(8))
    args += ',\n    ' + ', '.join('float weight' + str(s) for s in range(8))
    body = []
    for s in range(8):
        body.append(f'''        if (count > {s}) {{
            const float dequantized = static_cast<float>(codes[{s} * width + col]) * scale{s};
            const auto received = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(dequantized);
            volatile float weighted = static_cast<float>(received) * weight{s};
            sum += weighted;
        }}
''')
    return '''__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void CombineRow(
    __ubuf__ int8_t* codes, __ubuf__ bfloat16_t* output, int width, int count,
    ''' + args + ''')
{
    for (int col = Simt::GetThreadIdx(); col < width; col += 256) {
        float sum = 0.0f;
''' + ''.join(body) + '''        output[col] = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(sum);
    }
}

'''


def combine_variant(text, mode):
    if mode not in ('baseline', 'simt'):
        raise ValueError('Combine mode must be baseline or simt')
    if mode == 'baseline':
        return text
    marker = 'extern "C" __global__ __aicore__ void LiquidCombine('
    if text.count(marker) != 1:
        raise ValueError('Unknown Combine signature')
    start = text.index(marker)
    prefix, body = text[:start], text[start:]
    body = _replace(body, '    TBuf<TPosition::VECCALC> scratch;\n', '')
    scratch = '''    pipe.InitBuffer(scratch, 3 * width * sizeof(float));
    auto sum = scratch.Get<float>();
    auto term = sum[width];
    auto mid = sum[2 * width].ReinterpretCast<half>();
    auto rounded = mid.ReinterpretCast<bfloat16_t>();
'''
    body = _replace(body, scratch, '')
    body = _replace(body, '    TokenScales meta[2];\n', '    TokenScales meta[2]{};\n')
    math = '''        Duplicate(sum, 0.0f, width);
        for (int s = 0; s < meta[bank].count; ++s) {
            // Half represents every INT8 exactly. Round the dequantized
            // contribution to BF16 before weighting, then accumulate in FP32.
            Cast(mid, codes[s * width], RoundMode::CAST_NONE, width);
            Cast(term, mid, RoundMode::CAST_NONE, width);
            Muls(term, term, meta[bank].scale[s], width);
            Cast(rounded, term, RoundMode::CAST_RINT, width);
            Cast(term, rounded, RoundMode::CAST_NONE, width);
            Muls(term, term, meta[bank].weight[s], width);
            Add(sum, sum, term, width);
        }
        inputs.FreeTensor(codes);
        auto out = outputs.AllocTensor<bfloat16_t>();
        Cast(out, sum, RoundMode::CAST_RINT, width);
'''
    arguments = ', '.join(f'm.scale[{s}]' for s in range(8)) + ',\n            '
    arguments += ', '.join(f'm.weight[{s}]' for s in range(8))
    fused = '''        auto out = outputs.AllocTensor<bfloat16_t>();
        const auto& m = meta[bank];
        Simt::VF_CALL<CombineRow>(Simt::Dim3{256},
            reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()), width, m.count,
            ''' + arguments + ''');
        inputs.FreeTensor(codes);
'''
    body = _replace(body, math, fused)
    # SIMT's Data Cache partition must exclude the complete TPipe footprint.
    # 2 input slots * 8*width bytes + 2 BF16 output slots * 2*width bytes.
    body = _replace(body, 'LiquidCombine<<<liquid256::blocks, nullptr, stream>>>',
                    'LiquidCombine<<<liquid256::blocks, 20 * width, stream>>>')
    # Keep LoadContributions next to LiquidCombine for routing/trace tooling.
    insert = prefix.index('__aicore__ inline void LoadContributions(')
    return prefix[:insert] + combine_helper() + prefix[insert:] + body
