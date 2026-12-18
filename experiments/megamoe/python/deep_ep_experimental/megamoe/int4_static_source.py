"""Fixed-shape device variants; replay routing and peer epochs remain data.

The C ABI is unchanged. Shape guards reject calls for a different binary.
Generated headers and their hashes are retained beside the compiled library.
"""
import re


def validate_shape(shape):
    if (not isinstance(shape,tuple) or len(shape) != 4 or
        any(type(value) is not int for value in shape) or
        shape[:3] not in ((3840,1280,24),(4096,1536,40)) or not 1 <= shape[3] <= 512):
        raise ValueError('Static shape requires (H,I,local,BS) for case3/case4 and BS 1..512')
    return shape


def _replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f'Static shape source anchor changed: {old[:100]!r}')
    return source.replace(old,new)


def _end(source,start,opening='(',closing=')'):
    depth = 0
    for index in range(start,len(source)):
        if source[index] == opening: depth += 1
        elif source[index] == closing:
            depth -= 1
            if depth == 0: return index
    raise ValueError('Unbalanced source while specializing a fixed shape')


def _args(source):
    # Arguments in the supported launch sites contain casts, braces and templates.
    result,depth,start = [],0,0
    for index,char in enumerate(source):
        if char in '({[<': depth += 1
        elif char in ')}]>': depth -= 1
        elif char == ',' and depth == 0:
            result.append(source[start:index].strip())
            start = index+1
    result.append(source[start:].strip())
    return result


def _freeze(source,name,constants):
    """Remove formal dimensions and matching call arguments, including VF_CALL."""
    pattern = re.compile(r'(Simt::VF_CALL<'+name+r'(?:<[^<>]*>)?>|\b'+name+
                         r'(?:<[^<>]*>)?(?:<<<[^;\n]*?>>>)?)\s*\(')
    sites = []
    definition = None
    for match in pattern.finditer(source):
        start = match.end()-1
        stop = _end(source,start)
        params = _args(source[start+1:stop])
        following = source[stop+1:].lstrip()
        is_definition = following.startswith('{')
        if is_definition:
            if definition is not None: raise ValueError(f'Duplicate definition: {name}')
            indices = {index for index,param in enumerate(params)
                       if param.rsplit(' ',1)[-1] in constants}
            if len(indices) != len(constants): raise ValueError(f'Missing dimensions: {name}')
            definition = (indices,len(params))
        sites.append((match.group(1),start,stop,params,is_definition))
    if definition is None: raise ValueError(f'Missing static kernel/helper: {name}')
    indices,total = definition
    edits = []
    for prefix,start,stop,params,is_definition in sites:
        extra = int(prefix.startswith('Simt::VF_CALL<'))
        if len(params) != total+extra:
            raise ValueError(f'Argument count changed for {name}: {len(params)} != {total+extra}')
        kept = [param for index,param in enumerate(params) if index-extra not in indices]
        edits.append((start+1,stop,', '.join(kept)))
        if is_definition:
            brace = source.index('{',stop+1)
            declarations = ''.join(f'\n    constexpr {kind} {key} = {value};'
                                   for key,(kind,value) in constants.items())
            edits.append((brace+1,brace+1,declarations))
    for start,stop,value in sorted(edits,reverse=True): source = source[:start]+value+source[stop:]
    return source


def _body(source,name,body):
    match = re.search(r'\b'+name+r'\(',source)
    if match is None: raise ValueError(f'Missing host entry: {name}')
    stop = _end(source,match.end()-1)
    brace = source.index('{',stop)
    last = _end(source,brace,'{','}')
    return source[:brace+1]+'\n'+body+'\n'+source[last:]


def static_sources(headers,shape):
    h,i,local,bs = validate_shape(shape)
    slots,experts,capacity = bs*8,local*16,(bs*128+255)//256+local
    result = dict(headers)
    for name in ('liquid.hpp','liquid_gmm.hpp','exchange.hpp'):
        if name not in result: raise ValueError(f'Missing static source {name}')
    dims = dict(experts=('int',experts),slots=('int',slots),width=('int',h))
    text = result['exchange.hpp']
    wire_start = text.index('struct Wire {')
    wire_stop = text.index('\n};',wire_start)+3
    wire = text[wire_start:wire_stop]
    for name,value in (('slots',slots),('width',h),('local',local)):
        wire = _replace(wire,f'    int {name};',f'    static constexpr int {name} = {value};')
    text = text[:wire_start]+wire+text[wire_stop:]
    text = _replace(text,'Wire w{rank, slots, width, local};','Wire w{rank};',4)
    for name in ('LiquidRoute','LiquidPackDispatch','LiquidSmoothDispatch'):
        keys = ('experts','slots') if name == 'LiquidRoute' else ('experts','slots','width')
        text = _freeze(text,name,{key:dims[key] for key in keys})
    for name in ('RouteSmall','RouteLarge'):
        text = _freeze(text,name,{key:dims[key] for key in ('experts','slots')})
    text = _freeze(text,'PackDispatch',dict(experts=('int',experts),slots=('int',slots),words=('int',h//4)))
    text = _freeze(text,'CopyToken',dict(words=('int',h//4)))
    text = _freeze(text,'BuildMap',dict(slots=('int',slots),local=('int',local)))
    text = _freeze(text,'MoveRows',dict(slots=('int',slots),local=('int',local),width=('int',h//4)))
    text = _freeze(text,'SmoothRow',dict(vectors=('uint16_t',h//64)))
    result['exchange.hpp'] = text

    text = result['liquid.hpp']
    for name in ('QuantRow','LiquidQuantRow'):
        text = _freeze(text,name,dict(count=('int',f'stage == Input ? {bs} : {local}')))
    text = _replace(text,'template <int stage>\n__global__ __aicore__ void LiquidProjection',
                    'template <int stage, int staticWidth>\n__global__ __aicore__ void LiquidProjection')
    text = _freeze(text,'LiquidProjection',dict(count=('int',local),width=('int','staticWidth')))
    text = text.replace('LiquidProjection<Activation>','LiquidProjection<Activation, '+str(i)+'>')
    text = text.replace('LiquidProjection<Return>','LiquidProjection<Return, '+str(h)+'>')
    text = _body(text,'liquid_static_quant',
        f'    LiquidQuantRow<Input, {h}><<<blocks, nullptr, stream>>>(\n'
        '        x, nullptr, nullptr, nullptr, nullptr, nullptr, smooth, q, s, nullptr);')
    if bs <= 10:
        body = (f'    if (smooth != nullptr) LiquidQuantRow<Activation, {i}><<<blocks, nullptr, stream>>>(\n'
                '        nullptr, dot, channels, rowScales, expertIds, ends, smooth, q, s, nullptr);\n'
                f'    else LiquidQuantRow<Return, {h}><<<blocks, nullptr, stream>>>(\n'
                '        nullptr, dot, channels, rowScales, expertIds, ends, nullptr, q, s, destinations);')
    else:
        body = (f'    if (smooth != nullptr) row_quant::LiquidProjection<Activation, {i}><<<blocks, nullptr, stream>>>(\n'
                '        dot, channels, rowScales, expertIds, ends, smooth, q, s, destinations);\n'
                f'    else row_quant::LiquidProjection<Return, {h}><<<blocks, nullptr, stream>>>(\n'
                '        dot, channels, rowScales, expertIds, ends, nullptr, q, s, destinations);')
    result['liquid.hpp'] = _body(text,'liquid_static_epilogue',body)

    text = result['liquid_gmm.hpp']
    start = text.index('extern "C" __global__ __aicore__ void LiquidGmm(')
    brace = text.index('{',start)
    last = _end(text,brace,'{','}')+1
    kernel = text[start:last]
    copies = []
    for phase,n,k in ((1,2*i,h),(2,h,i)):
        copy = kernel.replace('LiquidGmm(',f'LiquidGmm{phase}(')
        copy = _freeze(copy,f'LiquidGmm{phase}',dict(experts=('uint32_t',local),n=('uint32_t',n),k=('uint32_t',k)))
        copies.append(copy)
    text = text[:start]+'\n\n'.join(copies)+text[last:]
    result['liquid_gmm.hpp'] = _body(text,'liquid_gmm',
        f'    if (n == {2*i}) liquid256::gmm::LiquidGmm1<<<28, nullptr, stream>>>(x, packed, params, ends, dot);\n'
        '    else liquid256::gmm::LiquidGmm2<<<28, nullptr, stream>>>(x, packed, params, ends, dot);')
    if 'liquid_fragment.hpp' in result:
        text = _freeze(result['liquid_fragment.hpp'],'LiquidFragment',
                       dict(capacity=('uint32_t',capacity),experts=('uint32_t',local)))
        result['liquid_fragment.hpp'] = _body(text,'liquid_fragment',
            f'    liquid256::fragment::LiquidFragment<{h}, {i}><<<28, nullptr, stream>>>(x, xs, ends, w1, p1, s1,\n'
            '        w2, p2, s2, smooth, d1, d2, act, actScale, output, outputScale, destinations, flags);')
    if 'liquid_dispatch_fragment.hpp' in result:
        text = _freeze(result['liquid_dispatch_fragment.hpp'],'LiquidDispatchMix',
                       dict(capacity=('uint32_t',capacity),experts=('uint32_t',local),slots=('int',slots)))
        text = _replace(text,'Wire wire{rank, slots, H, L};','Wire wire{rank};')
        text = _body(text,'liquid_dispatch_reset',
            f'    liquid256::dispatch_fragment::LiquidDispatchReset<{h}, {local}><<<28, nullptr, stream>>>(base);')
        text = _body(text,'liquid_dispatch_metadata',
            f'    liquid256::dispatch_fragment::LiquidDispatchMetadata<{h}, {local}><<<15, nullptr, stream>>>(\n'
            '        base, ends, liquid256::Wire{rank});')
        text = _body(text,'liquid_dispatch_mix',
            f'    liquid256::dispatch_fragment::LiquidDispatchMix<{h}, {i}, {local}><<<28, nullptr, stream>>>(\n'
            '        symmetric, packed, packedScale, selfEnds, x, xs, ends, w1, p1, s1, w2, p2, s2, smooth,\n'
            '        d1, d2, act, actScale, output, outputScale, index, flags, rank);')
        result['liquid_dispatch_fragment.hpp'] = text
    return result


def check_static_call(name,args,shape):
    h,i,local,bs = validate_shape(shape)
    slots,experts = bs*8,local*16
    valid = True
    if name == 'liquid_route': valid = args[-3:-1] == (experts,slots) and args[-1] in (4,8)
    elif name in ('liquid_pack_dispatch','liquid_smooth_dispatch'): valid = args[-3:] == (experts,slots,h)
    elif name in ('liquid_send','liquid_move'):
        rank,s,width,count,phase = args[-5:]
        valid = 0 <= rank < 16 and (s,width,count) == (slots,h,local) and phase in ((0,1) if name == 'liquid_send' else (0,1,2))
    elif name in ('liquid_map','liquid_combine'):
        rank,s,width,count = args[-4:]
        valid = 0 <= rank < 16 and (s,width,count) == (slots,h,local)
    elif name == 'liquid_gmm': valid = args[-3:] in ((local,2*i,h),(local,h,i))
    elif name == 'liquid_static_quant': valid = args[-2:] == (bs,h)
    elif name == 'liquid_static_epilogue': valid = args[-3:] in ((local,i,int(bs>10)),(local,h,int(bs>10)))
    elif name == 'liquid_fragment': valid = args[-3:] == ((bs*128+255)//256+local,local,h)
    elif name == 'liquid_dispatch_reset': valid = args[-1] == h
    elif name == 'liquid_dispatch_metadata':
        rank,s,width,count = args[-4:]
        valid = 0 <= rank < 16 and (s,width,count) == (slots,h,local)
    elif name == 'liquid_dispatch_mix':
        capacity,count,rank,s,width = args[-5:]
        valid = 0 <= rank < 16 and (capacity,count,s,width) == ((bs*128+255)//256+local,local,slots,h)
    if not valid: raise ValueError(f'{name} arguments do not match compiled static shape {shape}')


class _StaticFunction:
    def __init__(self,function,name,shape):
        self.function,self.name,self.shape = function,name,shape

    def __call__(self,*args):
        check_static_call(self.name,args,self.shape)
        return self.function(*args)

    @property
    def argtypes(self): return self.function.argtypes

    @argtypes.setter
    def argtypes(self,value): self.function.argtypes = value

    @property
    def restype(self): return self.function.restype

    @restype.setter
    def restype(self,value): self.function.restype = value


class StaticLibrary:
    def __init__(self,library,shape):
        self.library,self.static_shape = library,validate_shape(shape)
        self._name = library._name

    def __getattr__(self,name):
        function = getattr(self.library,name)
        if not name.startswith('liquid_'): return function
        wrapped = _StaticFunction(function,name,self.static_shape)
        setattr(self,name,wrapped)
        return wrapped
