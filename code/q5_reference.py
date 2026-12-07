"""Наглядная Python-реализация одного блока Q5_0, без зависимостей.

Это объяснение алгоритма и независимая проверка результата native quantizer.
Полная модель квантуется библиотекой ggml для скорости и совместимости Metal.
Формат: FP16 scale (2 байта), старшие биты 32 кодов (4 байта),
пары младших 4 бит (16 байт). Итого 22 байта на 32 веса.
Основание: ggml-quants.c, quantize_row_q5_0_ref, pinned whisper.cpp v1.8.2.
"""
import struct


def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def quantize_block(values):
    if len(values)!=32:
        raise ValueError('Q5_0 requires exactly 32 weights')
    values=[f32(x) for x in values]
    # При равенстве модулей сохраняется первое значение, как в ggml.
    peak=max(values,key=abs)
    scale=f32(peak/-16.0)
    inv=f32(1.0/scale) if scale else 0.0
    # Сдвиг +16 превращает диапазон примерно [-16,15] в [0,31].
    # +0.5 и trunc воспроизводят округление reference kernel.
    codes=[min(31,int(f32(f32(x*inv)+16.5))) for x in values]
    high=sum(((code>>4)&1)<<i for i,code in enumerate(codes))
    low=bytes((codes[j]&15)|((codes[j+16]&15)<<4) for j in range(16))
    return struct.pack('<eI',scale,high)+low


def dequantize_block(block):
    if len(block)!=22:raise ValueError('Expected 22 bytes')
    scale,high=struct.unpack('<eI',block[:6]);low=block[6:]
    codes=[(low[j]&15)|(((high>>j)&1)<<4) for j in range(16)]
    codes += [(low[j]>>4)|(((high>>(j+16))&1)<<4) for j in range(16)]
    return [scale*(code-16) for code in codes]
