"""Opt-in scale coalescing for the frozen static URMA exchange layout."""


def coalesced_scale_variant(text, enabled=False):
    if type(enabled) is not bool:
        raise ValueError('Scale coalescing requires a boolean selector')
    if not enabled:
        return text
    original = '''    for (int i = 0; i < count; i += 128) {
        const int n = count - i < 128 ? count - i : 128;
        MegaMoeUrma::Put(base, offset + (dst + i) * w.width, codes + (src + i) * w.width, n * w.width, peer);
        MegaMoeUrma::Put(base, offset + capacity * w.width + (dst + i) * 4, scales + (src + i) * 4, n * 4, peer);
    }
    if (!returning || count) MegaMoeUrma::Quiet(peer);
'''
    replacement = '''    for (int i = 0; i < count; i += 128) {
        const int n = count - i < 128 ? count - i : 128;
        MegaMoeUrma::Put(base, offset + (dst + i) * w.width, codes + (src + i) * w.width, n * w.width, peer);
    }
    // The active peer scale range is contiguous and at most 4096 * 4 bytes.
    // Keep all code chunks and complete both planes before publishing done.
    if (count) {
        MegaMoeUrma::Put(base, offset + capacity * w.width + dst * 4,
                         scales + src * 4, count * 4, peer);
    }
    if (!returning || count) MegaMoeUrma::Quiet(peer);
'''
    if text.count(original) != 1:
        raise ValueError('Unknown LiquidSend scale layout or completion anchor')
    return text.replace(original, replacement)
