"""Use CANN 3510 register casts to fuse the existing eight contribution terms."""


def simd_helper():
    args = ', '.join('float scale' + str(s) for s in range(8))
    args += ',\n    ' + ', '.join('float weight' + str(s) for s in range(8))
    body = []
    for s in range(8):
        body.append(f'''        if (count > {s}) {{
            RegTensor<int8_t> packed;
            RegTensor<half> middle;
            RegTensor<float> term;
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(packed, codes + {s} * width + vector * 64);
            Cast<half, int8_t, row_quant::toBf16>(middle, packed, mask);
            Cast<float, half, row_quant::fromBf16>(term, middle, mask);
            Muls(term, term, scale{s}, mask);
            row_quant::RoundBF16(term, mask);
            Muls(term, term, weight{s}, mask);
            Add(sum, sum, term, mask);
        }}
''')
    return '''__simd_vf__ inline void CombineRow(
    __ubuf__ int8_t* codes, __ubuf__ bfloat16_t* output, int width, int count,
    ''' + args + ''')
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t vector = 0; vector < width / 64; ++vector) {
        RegTensor<float> sum;
        Duplicate(sum, 0.0f, mask);
''' + ''.join(body) + '''        RegTensor<bfloat16_t> rounded;
        Cast<bfloat16_t, float, row_quant::toBf16>(rounded, sum, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + vector * 64, rounded, mask);
    }
}

'''


def simd4_helper():
    args = ', '.join('float scale' + str(s) for s in range(8))
    args += ',\n    ' + ', '.join('float weight' + str(s) for s in range(8))
    signature = '__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* output, int width, int count,\n    ' + args
    functions = []
    for name, lanes in (('CombineFour',4),('CombineOne',1)):
        body = ['    using namespace AscendC::Reg;\n    auto mask = CreateMask<float, MaskPattern::ALL>();\n']
        for lane in range(lanes):
            body.append(f'    RegTensor<float> sum{lane};\n    Duplicate(sum{lane}, 0.0f, mask);\n')
        for slot in range(8):
            body.append(f'    if (count > {slot}) {{\n')
            for lane in range(lanes):
                body.append(f'''        {{
            RegTensor<int8_t> packed;
            RegTensor<half> middle;
            RegTensor<float> term;
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(packed, codes + {slot} * width + {lane} * 64);
            Cast<half, int8_t, row_quant::toBf16>(middle, packed, mask);
            Cast<float, half, row_quant::fromBf16>(term, middle, mask);
            Muls(term, term, scale{slot}, mask);
            row_quant::RoundBF16(term, mask);
            Muls(term, term, weight{slot}, mask);
            Add(sum{lane}, sum{lane}, term, mask);
        }}
''')
            body.append('    }\n')
        for lane in range(lanes):
            body.append(f'''    {{
        RegTensor<bfloat16_t> rounded;
        Cast<bfloat16_t, float, row_quant::toBf16>(rounded, sum{lane}, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + {lane} * 64, rounded, mask);
    }}
''')
        functions.append('__simd_callee__ inline void ' + name + '(\n    ' + signature + ')\n{\n' + ''.join(body) + '}\n\n')
    values = ', '.join('scale' + str(s) for s in range(8)) + ', ' + ', '.join('weight' + str(s) for s in range(8))
    functions.append('__simd_vf__ inline void CombineRow(\n    ' + signature + ')\n{\n' +
        '    uint16_t vector = 0;\n    for (; vector + 4 <= width / 64; vector += 4) {\n' +
        '        CombineFour(codes + vector * 64, output + vector * 64, width, count, ' + values + ');\n    }\n' +
        '    for (; vector < width / 64; ++vector) {\n' +
        '        CombineOne(codes + vector * 64, output + vector * 64, width, count, ' + values + ');\n    }\n}\n\n')
    return ''.join(functions)


def simd_variant(text, mode='simd'):
    if mode not in ('simd','simd4'):
        raise ValueError('Unknown SIMD Combine mode')
    first = '__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void CombineRow('
    last = '__aicore__ inline void LoadContributions('
    call = 'Simt::VF_CALL<CombineRow>(Simt::Dim3{256},\n            '
    if text.count(first) != 1 or text.count(last) != 1 or text.count(call) != 1:
        raise ValueError('Unknown SIMT Combine source for SIMD conversion')
    begin, end = text.index(first), text.index(last)
    if begin >= end:
        raise ValueError('Unknown Combine helper order')
    helper = simd_helper() if mode == 'simd' else simd4_helper()
    guarded = '#ifdef __DAV_C310_VEC__\n' + helper + '#endif\n\n'
    return (text[:begin] + guarded + text[end:]).replace(call,'CombineRow(')
