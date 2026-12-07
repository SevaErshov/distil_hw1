"""Воспроизводимое PTQ Whisper large-v3 и сравнение на русском FLEURS.

Python управляет всем экспериментом. Квантование и инференс выполняются
нативными операторами whisper.cpp: это необходимо для реального исполнения
упакованных весов на Metal, а не только имитации округления в FP32.
Скрипт не устанавливает пакеты глобально и не меняет настройки macOS.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import struct
import subprocess
import tarfile
import time
import unicodedata
import wave

ROOT = Path(__file__).resolve().parents[1] / "experiment"
CFG = json.loads((ROOT / 'config.json').read_text())
BIN = Path(os.environ.get('WHISPER_CPP_BIN', str(ROOT / 'vendor/whisper.cpp/build/bin')))
MODELS = ROOT / 'models'
DATA = ROOT / 'data'
RESULTS = ROOT / 'raw_results'
TABLES = ROOT.parent / 'results'
META = ROOT / 'provenance'


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def capture(cmd):
    p = subprocess.run(cmd, text=True, capture_output=True)
    return {'returncode': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}


def environment():
    """Сохраняем фактическое железо, сборку и состояние памяти, без серийного номера."""
    return {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'python': platform.python_version(), 'platform': platform.platform(),
        'hardware': capture(['sysctl', '-n', 'hw.memsize', 'hw.model', 'machdep.cpu.brand_string']),
        'macos': capture(['sw_vers']),
        'swap': capture(['sysctl', 'vm.swapusage']),
        'vm_stat': capture(['vm_stat']),
        'power': capture(['pmset', '-g', 'batt']),
        'thermal': capture(['pmset', '-g', 'therm']),
        'source_commit': capture(['git', '-C', str(ROOT/'vendor/whisper.cpp'), 'rev-parse', 'HEAD']),
        'free_disk_bytes': shutil.disk_usage(ROOT).free,
    }


def download(url, dest):
    """Атомарная загрузка; частичные файлы не считаются готовыми моделями."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    partial = dest.with_suffix(dest.suffix + '.part')
    subprocess.run(['curl', '-L', '--silent', '--show-error', '--fail', '--retry', '3', '--connect-timeout', '30',
                    '-o', str(partial), url], check=True)
    partial.replace(dest)


def prepare_data():
    """Берём небольшую выборку, не скачивая весь многогигабайтный корпус.

    Отбор по порядку tar-архива, длительности и уникальному ID предложения
    заранее зафиксирован в config.json. Эталонный текст и предсказания
    НЕ участвуют в выборе. Первый подходящий ID используется только для прогрева.
    Архив потоковый: извлекаем только безопасно именованные выбранные WAV.
    """
    frozen=json.loads((DATA/'manifest.json').read_text()) if (DATA/'manifest.json').exists() else None
    if frozen and all((ROOT/c['path']).exists() and sha256(ROOT/c['path'])==c['sha256']
                      for c in frozen['clips']):
        print('Frozen manifest and audio verified:', DATA/'manifest.json', flush=True)
        return
    base = f"https://huggingface.co/datasets/google/fleurs/resolve/{CFG['dataset_revision']}/data/ru_ru"
    download(base+'/test.tsv', DATA/'test.tsv')
    metadata = {}
    with (DATA/'test.tsv').open() as f:
        for line in f:
            row = line.rstrip('\n\r').split('\t')
            if len(row) != 7:
                raise ValueError('Unexpected FLEURS TSV schema')
            sid, filename, raw, normalized, _, samples, gender = row
            metadata[filename] = dict(sentence_id=sid, filename=filename,
                reference=raw, official_normalized=normalized,
                original_num_samples=int(samples), gender=gender)
    target = CFG['evaluation_clips'] + CFG['warmup_clips']
    seen = set(); selected = []
    (DATA/'raw').mkdir(parents=True, exist_ok=True)
    (DATA/'audio').mkdir(parents=True, exist_ok=True)
    url = base+'/audio/test.tar.gz'
    # curl writes progress to stderr; its stdout streams directly to tarfile.
    proc = subprocess.Popen(['curl', '-L', '--fail', '--connect-timeout', '30', url], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout, mode='r|gz') as archive:
            for entry in archive:
                filename = Path(entry.name).name
                if not entry.isfile() or filename not in metadata:
                    continue
                m = metadata[filename].copy()
                seconds = m['original_num_samples']/16000
                if m['sentence_id'] in seen or not CFG['min_seconds'] <= seconds <= CFG['max_seconds']:
                    continue
                safe_name = f'{len(selected):03d}_{filename}'
                raw_path = DATA/'raw'/safe_name
                raw_path.write_bytes(archive.extractfile(entry).read())
                wav_path = DATA/'audio'/safe_name
                # Fixed conversion shared by both variants: 16 kHz, mono, PCM16.
                subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', str(raw_path),
                    '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', str(wav_path)], check=True)
                with wave.open(str(wav_path)) as wav:
                    assert wav.getframerate() == 16000 and wav.getnchannels() == 1
                    duration = wav.getnframes()/wav.getframerate()
                m.update(path=str(wav_path.relative_to(ROOT)), duration_seconds=duration,
                         sha256=sha256(wav_path), raw_sha256=sha256(raw_path),
                         role='warmup' if len(selected)<CFG['warmup_clips'] else 'evaluation')
                selected.append(m); seen.add(m['sentence_id'])
                print(f'Selected {len(selected)}/{target}: {safe_name} {duration:.2f}s', flush=True)
                if len(selected) == target:
                    break
    finally:
        if proc.stdout: proc.stdout.close()
        if proc.poll() is None: proc.terminate()
        proc.wait()
    if len(selected) != target:
        raise RuntimeError(f'Only {len(selected)} clips; refusing incomplete experiment')
    manifest={'dataset': CFG['dataset'], 'revision': CFG['dataset_revision'],
        'split':'test', 'license':'CC-BY-4.0', 'archive_url':url,
        'metadata_sha256':sha256(DATA/'test.tsv'), 'selection':CFG['selection'], 'clips':selected}
    if frozen and manifest!=frozen:
        write_json(DATA/'manifest_regenerated.json',manifest)
        raise RuntimeError('Regenerated audio/metadata differs from frozen manifest; inspect manifest_regenerated.json. Original conversion used FFmpeg 8.0.1.')
    write_json(DATA/'manifest.json',manifest)


def prepare_model():
    """Загружаем исходный large-v3, а не готовую квантованную замену."""
    path=MODELS/'ggml-large-v3.bin'
    if not path.exists() and shutil.disk_usage(ROOT).free < 10*1024**3:
        raise RuntimeError('Free at least 10 GiB before downloading large-v3.')
    url=f"https://huggingface.co/ggerganov/whisper.cpp/resolve/{CFG['model_revision']}/ggml-large-v3.bin"
    download(url,path)
    # GGML header dimensions ensure this is full large-v3, not turbo or small.
    with path.open('rb') as f:
        header=struct.unpack('<12i',f.read(48))
    assert header[:11] == (0x67676d6c,51866,1500,1280,20,32,448,1280,20,32,128),header
    assert header[11] == 1, 'Expected predominantly FP16 weights'
    write_json(META/'baseline.json',{'url':url,'bytes':path.stat().st_size,
        'sha256':sha256(path),'header':header})


def quantize():
    """Post-training weight-only Q5_0 с нативным оператором ggml.

    Алгоритм: разделить выбранные двумерные тензоры на блоки по 32 веса;
    сохранить FP16 scale и 32 пятибитных кода. Размер блока 22 байта,
    т.е. 5.5 бит/вес с учётом scale. Нормализации, bias и исключённые
    позиционные embedding остаются float; активации и KV-кэш не квантованы
    этой процедурой. Число параметров/слоёв и математический граф не меняются.

    Используем проверенный библиотечный quantizer, а не замену весов на
    округлённые float: только упакованный формат даёт реальное сжатие.
    """
    src=MODELS/'ggml-large-v3.bin';dst=MODELS/'ggml-large-v3-q5_0.bin'
    if dst.exists() and (META/'quantization.json').exists(): return
    partial=dst.with_suffix('.part')
    cmd=[str(BIN/'quantize'),str(src),str(partial),'q5_0']
    start=time.perf_counter()
    META.mkdir(parents=True, exist_ok=True)
    with (META/'quantization.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    partial.replace(dst)
    write_json(META/'quantization.json',{'method':'PTQ weight-only Q5_0',
        'block_weights':32,'block_bytes':22,'calibration':None,'training':False,
        'command':cmd,'seconds':time.perf_counter()-start,'bytes':dst.stat().st_size,
        'sha256':sha256(dst),'source_sha256':sha256(src)})


def normalize(text):
    """Одинаково для эталона/гипотезы: NFKC, lower, ё→е, пунктуация→пробел.
    Числа не переписываем словами, не удаляем слова/ошибки по списку.
    """
    text=unicodedata.normalize('NFKC',text).lower().replace('ё','е')
    text=''.join(c if c.isalnum() or c.isspace() else ' ' for c in text)
    return ' '.join(text.split())


def edit_counts(ref,hyp):
    """Levenshtein с детерминированным tie-break: equal, substitute, delete, insert."""
    dp=[[(0,0,0)]*(len(hyp)+1) for _ in range(len(ref)+1)]
    for i in range(len(ref)+1):dp[i][0]=(0,i,0)
    for j in range(len(hyp)+1):dp[0][j]=(0,0,j)
    for i,a in enumerate(ref,1):
        for j,b in enumerate(hyp,1):
            if a==b:dp[i][j]=dp[i-1][j-1];continue
            s,d,ins=dp[i-1][j-1];sub=(s+1,d,ins)
            s,d,ins=dp[i-1][j];delete=(s,d+1,ins)
            s,d,ins=dp[i][j-1];insert=(s,d,ins+1)
            dp[i][j]=min((sub,delete,insert),key=sum)
    s,d,i=dp[-1][-1]
    return {'substitutions':s,'deletions':d,'insertions':i,'errors':s+d+i,'reference_units':len(ref)}


def run_one(variant, repetition):
    """Один процесс = загрузка + прогрев + 24 измеряемых файла.

    Отсечки времени: stderr 'main: processing' (после чтения WAV) и
    'output_json: saving' (после whisper_full_parallel, до сериализации).
    Это latency обработки одного клипа, не время загрузки модели и не
    полное время приложения. Wall time полного процесса сохраняется отдельно.
    Первый файл прогревочный; его latency не входит в показатели скорости.
    Все вычисления синхронно завершены к сериализации результата.
    """
    manifest=json.loads((DATA/'manifest.json').read_text())
    clips=manifest['clips']
    out=RESULTS/f'{variant}_r{repetition}'
    if (out/'run.json').exists():
        print('Existing run retained:',out,flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    model=MODELS/('ggml-large-v3.bin' if variant=='fp16' else 'ggml-large-v3-q5_0.bin')
    cmd=[str(BIN/'whisper-cli'),'-m',str(model),'-l','ru','-t',str(CFG['threads']),
         '-p','1','-bs','1','-bo','1','-tp','0','-nf','-nt','-mc','0','-fa','-oj']
    # No VAD / translation / context carryover / beam search: only weights differ.
    for idx,clip in enumerate(clips):
        path=ROOT/clip['path'];assert sha256(path)==clip['sha256']
        cmd += ['-f',str(path),'-of',str(out/f'clip_{idx:03d}')]
    write_json(out/'environment_before.json',environment())
    write_json(out/'command.json',cmd)
    started=time.perf_counter();records=[];clip_start=None
    with (out/'stdout.log').open('w') as stdout,(out/'stderr.log').open('w') as log:
        process=subprocess.Popen(['/usr/bin/time','-l',*cmd],stdout=stdout,stderr=subprocess.PIPE,
                                 text=True,bufsize=1)
        for line in process.stderr:
            now=time.perf_counter();log.write(line);log.flush()
            if 'main: processing ' in line:
                if clip_start is not None:raise RuntimeError('Unmatched start marker')
                clip_start=now
            if 'output_json: saving output to ' in line:
                if clip_start is None:raise RuntimeError('Missing start marker')
                elapsed=now-clip_start;idx=len(records);clip_start=None
                records.append({'index':idx,'seconds':elapsed})
                print(f'{variant} r{repetition}: {idx}/{len(clips)-1} {elapsed:.3f}s',flush=True)
        rc=process.wait()
    if rc!=0:raise RuntimeError(f'Inference failed ({rc}): {out}/stderr.log')
    wall=time.perf_counter()-started
    if len(records)!=len(clips):raise RuntimeError('Missing predictions/timing events')
    log=(out/'stderr.log').read_text()
    if 'using device Apple' not in log and 'Metal' not in log and 'METAL' not in log:
        raise RuntimeError('Metal execution not confirmed; inspect log')
    rss=re.search(r'(\d+)\s+maximum resident set size',log)
    for record,clip in zip(records,clips):
        pred=json.loads((out/f"clip_{record['index']:03d}.json").read_text())
        text=' '.join(s['text'] for s in pred['transcription']).strip()
        ref=normalize(clip['reference']);hyp=normalize(text)
        record.update(clip,hypothesis=text,normalized_reference=ref,normalized_hypothesis=hyp,
            word_counts=edit_counts(ref.split(),hyp.split()),
            char_counts=edit_counts(list(ref.replace(' ','')),list(hyp.replace(' ',''))))
    write_json(out/'environment_after.json',environment())
    write_json(out/'run.json',{'variant':variant,'repetition':repetition,
        'wall_seconds_including_load_warmup_io':wall,
        'peak_rss_bytes':int(rss.group(1)) if rss else None,
        'model_bytes':model.stat().st_size,'manifest_sha256':sha256(DATA/'manifest.json'),
        'records':records})


def benchmark():
    counts={}
    for variant in CFG['run_order']:
        counts[variant]=counts.get(variant,0)+1
        run_one(variant,counts[variant])
        time.sleep(CFG['cooldown_seconds'])


def summarize():
    summaries=[];all_runs={};predictions=[]
    for variant in ['fp16','q5_0']:
        runs=[json.loads((RESULTS/f'{variant}_r{i}'/'run.json').read_text())
              for i in range(1,CFG['repetitions']+1)]
        all_runs[variant]=runs
        batches=[[x for x in r['records'] if x['role']=='evaluation'] for r in runs]
        totals=[sum(x['seconds'] for x in batch) for batch in batches]
        duration=sum(x['duration_seconds'] for x in batches[0])
        word=sum(x['word_counts']['reference_units'] for x in batches[0])
        chars=sum(x['char_counts']['reference_units'] for x in batches[0])
        wers=[sum(x['word_counts']['errors'] for x in b)/word for b in batches]
        cers=[sum(x['char_counts']['errors'] for x in b)/chars for b in batches]
        summary={'variant':variant,'clips':len(batches[0]),'audio_seconds':duration,
            'reference_words':word,'wer':statistics.mean(wers),'wer_runs':wers,
            'cer':statistics.mean(cers),'cer_runs':cers,'processing_seconds_runs':totals,
            'processing_seconds_median':statistics.median(totals),
            'rtf_median':statistics.median(totals)/duration,
            'peak_rss_bytes_runs':[r['peak_rss_bytes'] for r in runs],
            'peak_rss_bytes_median':statistics.median(r['peak_rss_bytes'] for r in runs),
            'model_bytes':runs[0]['model_bytes'],
            'predictions_identical_across_repeats':all(
                [x['normalized_hypothesis'] for x in b]==[x['normalized_hypothesis'] for x in batches[0]] for b in batches),
            'wall_seconds_including_load_warmup_io':[r['wall_seconds_including_load_warmup_io'] for r in runs]}
        summaries.append(summary)
        for x in batches[0]:predictions.append({'variant':variant,**x})
    base,q=summaries
    result={'variants':summaries,'speedup':base['processing_seconds_median']/q['processing_seconds_median'],
        'size_reduction_percent':100*(1-q['model_bytes']/base['model_bytes']),
        'wer_delta_percentage_points':100*(q['wer']-base['wer'])}
    # Paired bootstrap across utterances; repeated timing runs are not new test data.
    a=[x for x in all_runs['fp16'][0]['records'] if x['role']=='evaluation']
    b=[x for x in all_runs['q5_0'][0]['records'] if x['role']=='evaluation']
    assert [x['sentence_id'] for x in a]==[x['sentence_id'] for x in b]
    rng=random.Random(42);deltas=[]
    for _ in range(5000):
        ix=[rng.randrange(len(a)) for _ in a]
        den=sum(a[i]['word_counts']['reference_units'] for i in ix)
        deltas.append(100*sum(b[i]['word_counts']['errors']-a[i]['word_counts']['errors'] for i in ix)/den)
    deltas.sort();result['wer_delta_paired_bootstrap_95pct_pp']=[deltas[125],deltas[4874]]
    result['bootstrap_note']='5000 paired resamples, seed 42, first repetition; convenience sample, not population guarantee'
    write_json(TABLES/'summary.json',result)
    write_json(RESULTS/'predictions.json',predictions)
    with (TABLES/'comparison.csv').open('w') as f:
        keys=['variant','clips','audio_seconds','reference_words','wer','cer','processing_seconds_median','rtf_median','peak_rss_bytes_median','model_bytes']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in summaries:w.writerow({k:row[k] for k in keys})
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['data','model','quantize','benchmark','summarize','environment'])
    args=parser.parse_args()
    {'data':prepare_data,'model':prepare_model,'quantize':quantize,'benchmark':benchmark,
     'summarize':summarize,'environment':lambda:write_json(RESULTS/'environment.json',environment())}[args.stage]()
