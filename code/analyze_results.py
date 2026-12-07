"""Дополнительные таблицы из сохранённых измерений, без повторного инференса."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'experiment/raw_results'
TABLES = ROOT/'results'


def main():
    TABLES.mkdir(parents=True,exist_ok=True)
    rows=[]; clips=[]
    for variant in ['fp16','q5_0']:
        for repetition in range(1,4):
            folder=RESULTS/f'{variant}_r{repetition}'
            run=json.loads((folder/'run.json').read_text())
            records=[r for r in run['records'] if r['role']=='evaluation']
            words=sum(r['word_counts']['reference_units'] for r in records)
            seconds=sum(r['seconds'] for r in records)
            duration=sum(r['duration_seconds'] for r in records)
            row={'variant':variant,'repetition':repetition,
                 'processing_seconds':seconds,'audio_seconds':duration,
                 'rtf':seconds/duration,'reference_words':words,
                 'word_errors':sum(r['word_counts']['errors'] for r in records),
                 'wer':sum(r['word_counts']['errors'] for r in records)/words,
                 'peak_rss_bytes':run['peak_rss_bytes'],
                 'wall_seconds':run['wall_seconds_including_load_warmup_io']}
            log=(folder/'stderr.log').read_text()
            # Native timers include the warmup utterance: separate from main latency.
            for name in ['load','mel','sample','encode','decode','batchd','prompt','total']:
                match=re.search(rf'\b{name} time\s*=\s*([\d.]+) ms',log)
                row[f'native_{name}_ms_including_warmup']=float(match.group(1)) if match else None
                count=re.search(rf'\b{name} time\s*=\s*[\d.]+ ms /\s*(\d+) runs',log)
                row[f'native_{name}_runs_including_warmup']=int(count.group(1)) if count else None
            for phase in ['before','after']:
                env=json.loads((folder/f'environment_{phase}.json').read_text())
                row[f'swap_{phase}']=env['swap']['stdout']
                row[f'power_{phase}']=env['power']['stdout'].replace('\n',' ')
                row[f'thermal_{phase}']=env['thermal']['stdout'].replace('\n',' ')
            rows.append(row)
            for r in records:
                clips.append({'variant':variant,'repetition':repetition,
                    'sentence_id':r['sentence_id'],'filename':r['filename'],
                    'duration_seconds':r['duration_seconds'],'processing_seconds':r['seconds'],
                    'reference':r['reference'],'hypothesis':r['hypothesis'],
                    **r['word_counts']})
    for filename,records in [('runs.csv',rows),('utterances.csv',clips)]:
        with (TABLES/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader();writer.writerows(records)
    (RESULTS/'run_details.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    print('Saved runs.csv, utterances.csv, run_details.json')


if __name__=='__main__':main()
